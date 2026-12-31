// What the derivative transform needs of the backend beyond ordinary code: moving a
// derivative to its parameter's device, and `.detach()`.

use inkwell::module::Linkage;
use inkwell::values::{BasicValueEnum, FunctionValue};
use neuro_hir::HirExpr;

use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// The private method a generated derivative returns each tensor gradient through,
/// `w.__derivative_home(g)`. The language reserves `__` in every declared name, so no
/// program can call it.
const HOME_METHOD: &str = "__derivative_home";

/// Whether `method` on a receiver of type `recv` is [`HOME_METHOD`].
pub(crate) fn is_derivative_home(recv: &Type, method: &str) -> bool {
    method == HOME_METHOD && matches!(recv.referent(), Type::Tensor { .. })
}

impl<'ctx> CodegenContext<'ctx> {
    /// Lower `param.__derivative_home(derivative)`: the derivative's own handle, its elements
    /// moved to the device `param` lives on.
    pub(crate) fn codegen_derivative_home(
        &mut self,
        param: &HirExpr,
        args: &[HirExpr],
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let [derivative] = args else {
            return Err(CodegenError::InternalError(
                "a derivative is moved home alone".to_string(),
            ));
        };
        let handle = self.tensor_receiver_handle(param, &Type::from_hir(&param.ty))?;
        let BasicValueEnum::PointerValue(value) = self.codegen_expr(derivative)? else {
            return Err(CodegenError::InternalError(
                "a derivative does not lower to a tensor handle".to_string(),
            ));
        };
        self.mark_moved_for_drop(derivative)?;
        let home = self.derivative_home_fn(&Type::from_hir(&derivative.ty));
        self.builder
            .build_call(home, &[handle.into(), value.into()], "")?;
        Ok(value.into())
    }

    /// The private `void (param, derivative)` that moves a derivative of `derivative_ty` to
    /// its parameter's device. The reverse of a reduction builds a host tensor whatever the
    /// parameter's device, so the rule's last operation cannot decide where it lands.
    fn derivative_home_fn(&mut self, derivative_ty: &Type) -> FunctionValue<'ctx> {
        if let Some((function, _)) = self
            .derivative_homes
            .iter()
            .find(|(_, ty)| ty == derivative_ty)
        {
            return *function;
        }
        let ptr = self.context.ptr_type(inkwell::AddressSpace::default());
        let fn_type = self
            .context
            .void_type()
            .fn_type(&[ptr.into(), ptr.into()], false);
        let name = format!("__neuro_derivative_home_{}", self.derivative_homes.len());
        let function = self
            .module
            .add_function(&name, fn_type, Some(Linkage::Private));
        self.derivative_homes
            .push((function, derivative_ty.clone()));
        function
    }

    /// Give each [`Self::derivative_home_fn`] its body. Run after every function body,
    /// since only then is it known whether a tensor can leave the host: a program with no
    /// GPU runtime moves nothing, and an empty body is all it pays.
    pub(crate) fn define_derivative_homes(&mut self) -> CodegenResult<()> {
        let moves_tensors = self.requires_gpu_runtime() && !cfg!(target_os = "windows");
        for (function, derivative_ty) in self.derivative_homes.clone() {
            let entry = self.context.append_basic_block(function, "entry");
            self.builder.position_at_end(entry);
            self.current_function = Some(function);
            if moves_tensors {
                let handle_of = |index| {
                    function
                        .get_nth_param(index)
                        .map(BasicValueEnum::into_pointer_value)
                        .ok_or_else(|| {
                            CodegenError::InternalError("derivative home lost a handle".to_string())
                        })
                };
                let (param, derivative) = (handle_of(0)?, handle_of(1)?);
                let to_host = self.dlpack_on_host(param)?;
                let index = self.dlpack_device_index(param)?;
                self.transfer_tensor(derivative, &derivative_ty, to_host, index)?;
            }
            self.builder.build_return(None)?;
        }
        self.current_function = None;
        Ok(())
    }

    /// `.detach()`: the receiver's handle, consumed and handed on. The gradient fence itself
    /// is the derivative transform's.
    pub(crate) fn codegen_tensor_detach(
        &mut self,
        receiver: &HirExpr,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let value = self.codegen_expr(receiver)?;
        self.mark_moved_for_drop(receiver)?;
        Ok(value)
    }
}
