//! What a name written in a module refers to, and what each module lets others see.

use crate::ModuleError;

use super::{ModuleGraph, ROOT, Reexport, canonical_name};

/// The functions the compiler provides in every module. No module declares them, so a
/// reference to one that no scope accounts for is left for the type checker.
const BUILTIN_FUNCTIONS: [&str; 4] = ["assert", "grad", "panic", "unreachable"];

pub(crate) fn is_builtin_function(name: &str) -> bool {
    BUILTIN_FUNCTIONS.contains(&name)
}

impl ModuleGraph {
    /// Reject reaching module `target` from `from` when it is an inline block that keeps
    /// to its enclosing module: a block without `export` is reached only from inside the
    /// module that declares it.
    pub(crate) fn check_block_reachable(
        &self,
        from: usize,
        target: usize,
    ) -> Result<(), ModuleError> {
        let Some(parent) = self.modules[target].parent else {
            return Ok(());
        };
        let name = self.modules[target]
            .path
            .rsplit("::")
            .next()
            .unwrap_or_default();
        if self.modules[parent].exported_blocks.contains(name) || self.encloses(parent, from) {
            return Ok(());
        }
        Err(ModuleError::PrivateItem {
            module: self.path_of(parent).to_string(),
            item: name.to_string(),
            from: self.display(from).to_string(),
        })
    }

    /// Is module `inner` the module `outer`, or a block written inside it at any depth?
    pub(crate) fn encloses(&self, outer: usize, inner: usize) -> bool {
        let mut current = Some(inner);
        while let Some(id) = current {
            if id == outer {
                return true;
            }
            current = self.modules[id].parent;
        }
        false
    }

    /// The inline block module `id` declares as `name`.
    pub(crate) fn inline_child(&self, id: usize, name: &str) -> Option<usize> {
        self.modules[id].inline_children.get(name).copied()
    }

    /// The inline block `name` in scope in module `from`: its own, or an enclosing
    /// module's, nearest first.
    pub(crate) fn lexical_block(&self, from: usize, name: &str) -> Option<usize> {
        let mut current = Some(from);
        while let Some(id) = current {
            if let Some(block) = self.modules[id].inline_children.get(name) {
                return Some(*block);
            }
            current = self.modules[id].parent;
        }
        None
    }

    /// Does module `from`, or a module enclosing it, declare a type called `name`?
    pub(crate) fn lexical_type(&self, from: usize, name: &str) -> bool {
        let mut current = Some(from);
        while let Some(id) = current {
            if self.modules[id].declared_types.contains(name) {
                return true;
            }
            current = self.modules[id].parent;
        }
        false
    }

    /// Does module `id` itself declare `name`, as an item or an inline block? An import
    /// may not bind such a name: the two would compete for one spelling.
    pub(crate) fn declares_own(&self, id: usize, name: &str) -> bool {
        self.modules[id].declared.contains(name)
            || self.modules[id].inline_children.contains_key(name)
    }

    /// Does module `id` declare `name`, or re-export it?
    pub(crate) fn declares(&self, id: usize, name: &str) -> bool {
        self.modules[id].declared.contains(name) || self.modules[id].reexports.contains_key(name)
    }

    pub(crate) fn declares_type(&self, id: usize, name: &str) -> bool {
        let (origin, item) = self.flat_origin(id, name);
        self.modules[origin].declared_types.contains(&item)
    }

    pub(crate) fn declares_enum(&self, id: usize, name: &str) -> bool {
        let (origin, item) = self.flat_origin(id, name);
        self.modules[origin].declared_enums.contains(&item)
    }

    /// Does any module in the graph hold an inline `module {name} { ... }` block?
    ///
    /// Used only to explain a path that resolved nothing: a block is reached from inside
    /// the module that declares it, which is the one way a real module can fail to be found.
    pub(crate) fn has_inline_block_named(&self, name: &str) -> bool {
        self.modules.iter().enumerate().any(|(id, module)| {
            Some(id) != self.std_root && module.inline_children.contains_key(name)
        })
    }

    /// Does `std::prelude` declare `name`?
    pub(crate) fn prelude_declares(&self, name: &str) -> bool {
        self.prelude
            .is_some_and(|prelude| self.modules[prelude].declared.contains(name))
    }

    /// Does module `from` see a `std::prelude` type called `name` bare? Such a head opens a
    /// type path (`Option::Some`), exactly as a type the module declares does.
    pub(super) fn prelude_type(&self, from: usize, name: &str) -> bool {
        !self.no_prelude(from)
            && self
                .prelude
                .is_some_and(|prelude| self.modules[prelude].declared_types.contains(name))
    }

    /// Is `name` reachable from outside module `id`?
    ///
    /// A re-export is reachable by construction: making a name reachable through this
    /// module is the whole of what `export import` does.
    pub(crate) fn exports(&self, id: usize, name: &str) -> bool {
        self.modules[id].exported.contains(name) || self.modules[id].reexports.contains_key(name)
    }

    /// The module and name a reference to `name` in module `id` ultimately lands on.
    ///
    /// Re-export targets are stored already followed to the end, so one hop is enough.
    pub(crate) fn flat_origin(&self, id: usize, name: &str) -> (usize, String) {
        match self.modules[id].reexports.get(name) {
            Some(target) => (target.module, target.item.clone()),
            None => (id, name.to_string()),
        }
    }

    /// The name module `id`'s declaration `name` carries once resolution is done: its
    /// module path in front of it, or the bare name for the root.
    ///
    /// `std::prelude`'s names stay bare like the root's: they are the language's own `Option`
    /// and `Range`, which the later passes know by name. A root declaration of one of them,
    /// or of a builtin function, therefore takes the root file's stem as its path, so the
    /// two coexist.
    pub(crate) fn canonical(&self, id: usize, name: &str) -> String {
        if Some(id) == self.prelude {
            return name.to_string();
        }
        if id == ROOT && (self.prelude_declares(name) || is_builtin_function(name)) {
            let stem = self.modules[ROOT]
                .file
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_default();
            return canonical_name(&stem, name);
        }
        canonical_name(&self.modules[id].path, name)
    }

    /// The canonical name a reference to `name` through module `id` lands on, following
    /// a re-export to the declaration.
    pub(crate) fn canonical_through(&self, id: usize, name: &str) -> String {
        let (origin, item) = self.flat_origin(id, name);
        self.canonical(origin, &item)
    }

    /// Record that module `id` re-exports `name`, reporting whether that was new.
    ///
    /// A chain of re-exports resolves one link per round, so the caller repeats until
    /// nothing is added.
    pub(crate) fn add_reexport(&mut self, id: usize, name: String, target: Reexport) -> bool {
        match self.modules[id].reexports.entry(name) {
            std::collections::hash_map::Entry::Occupied(_) => false,
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(target);
                true
            }
        }
    }

    /// Reject a reference from `from` into `module` naming a declaration that module
    /// keeps to itself. A module may always name its own declarations, and a block those
    /// of every module it is written inside: it is part of them.
    pub(crate) fn check_visible(
        &self,
        from: usize,
        module: usize,
        name: &str,
    ) -> Result<(), ModuleError> {
        if self.encloses(module, from) || self.exports(module, name) {
            return Ok(());
        }
        Err(ModuleError::PrivateItem {
            module: self.path_of(module).to_string(),
            item: name.to_string(),
            from: self.display(from).to_string(),
        })
    }

    /// Did this module's file opt out of the implicit prelude?
    pub(crate) fn no_prelude(&self, id: usize) -> bool {
        self.modules[id].no_prelude
    }
}
