// The passes over a whole program, in the order each needs the ones before it.

use ast_types::Item;

use super::{TypeChecker, grad_types, named_methods, os_intrinsics};

impl TypeChecker {
    /// Check a complete program
    pub(crate) fn check_program(&mut self, items: &[Item]) -> Result<(), ()> {
        let (items, written) = grad_types::with_gradient_structs(items);
        let items = &*items;
        self.written_grad_results = written;
        // Pass 0z: reject declared names containing the reserved `__` separator before
        // anything mangles with it, so a collision surfaces as a diagnostic on the
        // declaration rather than as a duplicate symbol in the backend.
        self.check_reserved_names(items);
        self.check_attribute_names(items);
        self.check_parameter_splices(items);
        self.library_modules = os_intrinsics::library_modules(items);
        self.method_labels = named_methods::MethodLabels::collect(items);

        // Pass 0a: pre-register newtype NAMES so a newtype used as a struct
        // field, enum payload, or another newtype's inner resolves regardless of
        // source order. Inner types are resolved and validated in pass 1c, once every
        // nominal name is known.
        for item in items {
            if let Item::Newtype(def) = item {
                self.predeclare_newtype(def);
            }
        }

        // Pass 0: pre-register enum NAMES. Like a newtype, only the name is needed for
        // a struct field to resolve to it; the payloads are resolved in pass 1a, once
        // the structs an enum payload may name are registered too.
        for item in items {
            if let Item::Enum(def) = item {
                self.predeclare_enum(def);
            }
        }

        // Pass 0b: pre-register trait NAMES, so a struct field's `dyn Trait` resolves
        // although traits are registered after structs.
        for item in items {
            if let Item::Trait(def) = item {
                self.trait_names.insert(def.name.name.clone());
            }
        }

        // Pass 1: register struct definitions so type names resolve in method signatures.
        // Every name is declared before any field resolves, so a field may name a struct
        // declared after it. This also records each struct's Copy/Clone derivation intent.
        let structs: Vec<&ast_types::StructDef> = items
            .iter()
            .filter_map(|item| match item {
                Item::Struct(def) => Some(def),
                _ => None,
            })
            .filter(|def| self.predeclare_struct(def))
            .collect();
        for def in structs {
            self.resolve_struct_fields(def);
        }
        self.refresh_early_instances();

        // A hand-written `impl Copy` makes its struct `Copy` exactly as the derive does, so
        // it is recorded with the derives, before anything asks.
        self.register_copy_impls(items);

        // Pass 1a: resolve enum variant payloads, now that every nominal name exists.
        for item in items {
            if let Item::Enum(def) = item {
                self.resolve_enum_variants(def);
            }
        }

        // Pass 1c: resolve and validate newtype inner types now that every nominal
        // name is registered, and reject cycles.
        // Runs before Copy-derive validation so a struct with a newtype field
        // sees the newtype's real Copy-ness.
        self.resolve_newtype_inners(items);

        // Pass 1e: an enum or struct stored inline inside itself has no size. Runs once struct
        // fields, enum payloads and newtype inners are all resolved, since the cycle can
        // pass through any of them.
        self.reject_recursive_enums(items);
        self.reject_recursive_structs(items);

        // Pass 1b: validate `@derive(Copy)`: every field of a Copy struct must itself
        // be Copy. Runs after all structs are registered so a Copy field that is
        // another struct resolves regardless of source order.
        for item in items {
            if let Item::Struct(def) = item {
                self.validate_copy_derive(def);
            }
        }

        // Pass 1d: register trait declarations before impls so `impl Trait for T`
        // conformance and generic trait bounds can resolve the trait's method signatures.
        for item in items {
            if let Item::Trait(def) = item {
                self.register_trait(def);
            }
        }
        // Every trait is known now, which a supertrait's bindings are checked against and
        // an object-safety verdict reads through.
        self.preregister_supertraits(items);
        for item in items {
            if let Item::Trait(def) = item {
                self.register_supertraits(def);
            }
        }
        self.reject_supertrait_cycles(items);
        self.check_trait_assoc_names(items);
        self.traits_registered = true;
        self.check_deferred_object_safety();

        // Pass 2: register impl method signatures (uses struct_defs from pass 1).
        for item in items {
            if let Item::Impl(def) = item {
                // `impl<'a> View<'a>` names the type's lifetimes as a use of it does.
                self.lifetime_args_match(
                    &def.type_name.name,
                    def.type_lifetimes.len(),
                    def.type_name.span,
                );
                if def.generics.is_empty() && def.type_args.is_empty() {
                    let _ = self.register_impl(def);
                } else {
                    self.register_generic_impl(def);
                }
            }
        }

        // Pass 2a: an instance made before the generic impls were registered, by a struct
        // field (`w: Wrap<i32>`) or an impl signature, receives them now, so it meets a
        // bound or a derive's field rule exactly as an instance made later does.
        for (instance, template, span) in self.deferred_instance_derives.clone().unwrap_or_default()
        {
            if let Some((_, args)) = self.struct_instances.get(&instance).cloned() {
                self.instantiate_impls_for(&template, &instance, &args, span);
            }
        }

        // Pass 2b: supertrait check, after all impls are registered so it is
        // independent of source order.
        self.check_supertraits(items);

        // Pass 2c: a derived trait and a hand-written impl of the same trait are two
        // implementations, and each consumer would silently pick one. Runs after every
        // impl is registered so the check is independent of source order.
        self.check_derive_impl_conflicts(items);

        // Pass 2d: the field rules of `@derive(Debug)`, `Clone`, `PartialEq` and
        // `Hashable`. A field may implement the trait by hand, so they run once every impl
        // is registered, for the structs and for the instances made so far alike.
        for item in items {
            if let Item::Struct(def) = item {
                self.validate_field_derives(def);
            }
        }
        for (instance, template, span) in self.deferred_instance_derives.take().unwrap_or_default()
        {
            self.validate_instance_derives(&instance, &template, span);
        }

        // Pass 3: register module-level constants so they are visible in function bodies
        // regardless of source order.
        for item in items {
            if let Item::Const(def) = item {
                let _ = self.register_const_item(def);
            }
        }

        // Pass 3b: register every free function's signature before any body is checked,
        // so a call resolves regardless of source order, and so mutually recursive
        // functions can name each other at all.
        for item in items {
            if let Item::Function(func) = item {
                let _ = self.register_function_signature(func);
            }
        }
        // Pass 3b': each return-position `impl Trait` takes the type its body produces,
        // which a body can only be checked for once every other signature is known.
        self.resolve_impl_returns(items);

        // Pass 3c: `@grad` signatures, which need every signature registered so the names
        // the derivative transform generates can be tested against the whole program.
        self.check_grad_attributes(items);
        self.check_gpu_attributes(items);
        self.check_kernel_attributes(items);
        self.check_test_attributes(items);
        self.check_track_caller_attributes(items);

        // Pass 4: check function, method, and const bodies. Each body is checked as the
        // module it was written in, which is what a private field is measured against.
        for item in items {
            match item {
                Item::Function(func) => {
                    self.current_module = func.module;
                    let _ = self.check_function(func);
                }
                Item::Impl(def) => {
                    self.current_module = def.module;
                    if def.generics.is_empty() && def.type_args.is_empty() {
                        self.check_impl(def);
                    } else {
                        self.check_generic_impl(def);
                    }
                }
                Item::Const(def) => {
                    self.current_module = def.module;
                    let warnings_before = self.warnings.len();
                    let _ = self.check_const_item(def);
                    self.drop_allowed_warnings(warnings_before, &def.attributes);
                }
                // Enums, newtypes, and traits carry no directly-checked bodies. Trait
                // default-method bodies are checked through the impl copies the parser
                // injects; the trait declaration itself is validated at registration.
                // Imports, inline `module` blocks, and the `@no_prelude` marker are
                // consumed by module resolution and never reach the checker.
                Item::Struct(_)
                | Item::Enum(_)
                | Item::Newtype(_)
                | Item::Trait(_)
                | Item::Import(_)
                | Item::Module(_)
                | Item::NoPrelude(_) => {}
            }
        }

        // Pass 5: lint passes, independent of type errors so the developer
        // always sees style guidance alongside other diagnostics.
        self.run_lints(items);

        if self.has_errors() { Err(()) } else { Ok(()) }
    }
}
