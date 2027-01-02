// Generic structs and enums, and the instances made of them.

use std::collections::HashMap;

use crate::types::Type;

use super::declarations::mangle_struct_instance;
use super::{EnumVariantInfo, TypeChecker};

impl TypeChecker {
    /// Each generic struct and enum template's parameter names, by template name.
    pub(crate) fn template_params(&self) -> HashMap<String, Vec<String>> {
        let structs = self.generic_structs.iter().map(|(n, d)| (n, &d.generics));
        let enums = self.generic_enums.iter().map(|(n, d)| (n, &d.generics));
        structs
            .chain(enums)
            .map(|(name, generics)| {
                let params = generics.iter().map(|g| g.name.name.clone()).collect();
                (name.clone(), params)
            })
            .collect()
    }

    /// Whether `name` is a registered generic enum template: usable as a type only
    /// with type arguments.
    pub(crate) fn is_generic_enum(&self, name: &str) -> bool {
        self.generic_enums.contains_key(name)
    }

    /// The generic parameter names of an enum template, in declaration order (which is
    /// also the type-argument order).
    pub(crate) fn generic_enum_params(&self, name: &str) -> Vec<String> {
        self.generic_enums
            .get(name)
            .map(|def| def.generics.iter().map(|g| g.name.name.clone()).collect())
            .unwrap_or_default()
    }

    /// The generic enum a monomorphized instance was built from, if `name` is an
    /// instance. A non-generic enum has no base.
    pub(crate) fn enum_instance_base(&self, name: &str) -> Option<String> {
        self.instance_parts(name)
            .filter(|(base, _)| self.is_generic_enum(base))
            .map(|(base, _)| base)
    }

    /// The generic struct or enum `name` is an instance of, with its type arguments.
    ///
    /// A template's own name is its instance under its own parameters: inside
    /// `impl<T> Cell<T>` the receiver is the template, so `Cell<T>` written there must be
    /// the same type, and a substitution of `T` rebuilds it like any other instance.
    pub(crate) fn instance_parts(&self, name: &str) -> Option<(String, Vec<Type>)> {
        if let Some(parts) = self
            .enum_instances
            .get(name)
            .or_else(|| self.struct_instances.get(name))
        {
            return Some(parts.clone());
        }
        let generics = match self.generic_enums.get(name) {
            Some(def) => &def.generics,
            None => &self.generic_structs.get(name)?.generics,
        };
        let own = generics
            .iter()
            .map(|g| Type::Generic(g.name.name.clone()))
            .collect();
        Some((name.to_string(), own))
    }

    /// The name the instance of `base` with `args` is registered under. A type parameter and
    /// a struct may be spelled alike (`Option<&T>` in the library beside a program's
    /// `struct T`), so a readable name that other arguments already took gets a mark.
    pub(super) fn instance_name(&self, base: &str, args: &[Type]) -> String {
        let mut name = mangle_struct_instance(base, args);
        while self
            .instance_parts(&name)
            .is_some_and(|(_, own)| own != args)
        {
            name.push('\'');
        }
        name
    }

    /// Instantiate the generic struct or enum `base` with `args`, which may name the type
    /// parameters in scope. Arguments that are the template's own parameters give the
    /// template itself (see [`Self::instance_parts`]).
    pub(crate) fn instantiate_generic(
        &mut self,
        base: &str,
        args: &[Type],
        span: shared_types::Span,
    ) -> Type {
        let is_enum = self.is_generic_enum(base);
        if self
            .instance_parts(base)
            .is_some_and(|(_, own)| own == args)
        {
            return if is_enum {
                Type::Enum(base.to_string())
            } else {
                Type::Struct(base.to_string())
            };
        }
        if is_enum {
            self.instantiate_generic_enum(base, args, span)
        } else {
            self.instantiate_generic_struct(base, args, span)
        }
    }

    /// The type arguments of the enclosing function's return type, when it is an
    /// instance of the generic enum `base`.
    ///
    /// This is the fallback context for a construction that sits in a position no
    /// expected type reaches (a tail `if` branch or a bare statement), where the
    /// declared return type is the only thing that can say what `Result::Err(1)` means.
    /// Arguments the payload does determine still win; only the undetermined ones are
    /// taken from here.
    pub(crate) fn enum_return_type_args(&self, base: &str) -> Option<Vec<Type>> {
        let Some(Type::Enum(name)) = &self.current_function_return_type else {
            return None;
        };
        let (instance_base, args) = self.instance_parts(name)?;
        (instance_base == base).then_some(args)
    }

    /// The concrete instance a construction or pattern written with a generic enum's
    /// base name refers to, taken from the surrounding expected type.
    ///
    /// Returns the instance name when `expected` is an instance of `base`; `None`
    /// otherwise, which leaves the caller to infer the arguments from the payload.
    pub(crate) fn enum_instance_from_expected(
        &self,
        base: &str,
        expected: Option<&Type>,
    ) -> Option<String> {
        let Some(Type::Enum(name)) = expected else {
            return None;
        };
        (self.enum_instance_base(name).as_deref() == Some(base)).then(|| name.clone())
    }

    /// Look up a variant of an enum by name, returning its resolved info.
    pub(crate) fn lookup_enum_variant(
        &self,
        enum_name: &str,
        variant: &str,
    ) -> Option<&EnumVariantInfo> {
        self.enum_defs
            .get(enum_name)?
            .iter()
            .find(|v| v.name == variant)
    }
}
