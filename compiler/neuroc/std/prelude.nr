// `std::prelude`: the module every Neuro module imports implicitly, compiled into every
// program.
//
// These declarations are ordinary Neuro source, parsed by the same parser as user code and
// loaded as a module of the standard library. A module's own declaration of the same name
// shadows the entry here inside that module, so a program may define its own `Option` or
// `Result` beside these.

// The absence-or-presence type: `Option::Some(v)` carries a value, `Option::None`
// carries nothing.
export enum Option<T> {
    Some(T),
    None
}

// The success-or-failure type: `Result::Ok(v)` carries the produced value,
// `Result::Err(e)` the reason it failed.
export enum Result<T, E> {
    Ok(T),
    Err(E)
}

// The method surface that keeps a `match` out of the common cases. Each method consumes
// its receiver except the `is_*` tests, which only look at the tag. A callback is
// `once` because each is called at most one time, so any closure is accepted.
impl<T> Option<T> {
    func map<U>(self, f: once (T) -> U) -> Option<U> {
        match self {
            Option::Some(v) => Option::Some(f(v)),
            Option::None => Option::None
        }
    }
    func ok_or<E>(self, e: E) -> Result<T, E> {
        match self {
            Option::Some(v) => Result::Ok(v),
            Option::None => Result::Err(e)
        }
    }
    func is_some(&self) -> bool {
        match self {
            Option::Some(_) => true,
            Option::None => false
        }
    }
    func is_none(&self) -> bool {
        match self {
            Option::Some(_) => false,
            Option::None => true
        }
    }
}

impl<T, E> Result<T, E> {
    func map<U>(self, f: once (T) -> U) -> Result<U, E> {
        match self {
            Result::Ok(v) => Result::Ok(f(v)),
            Result::Err(e) => Result::Err(e)
        }
    }
    func map_err<F>(self, f: once (E) -> F) -> Result<T, F> {
        match self {
            Result::Ok(v) => Result::Ok(v),
            Result::Err(e) => Result::Err(f(e))
        }
    }
    func ok(self) -> Option<T> {
        match self {
            Result::Ok(v) => Option::Some(v),
            Result::Err(_) => Option::None
        }
    }
    func is_ok(&self) -> bool {
        match self {
            Result::Ok(_) => true,
            Result::Err(_) => false
        }
    }
    func is_err(&self) -> bool {
        match self {
            Result::Ok(_) => false,
            Result::Err(_) => true
        }
    }
}

// Why `string.parse::<T>()` refused its text. The backend builds these by name, and the
// driver leaves them out of the names a module may write bare: a word as plain as `Empty`
// stays the program's own.
export enum ParseError {
    Empty,
    Invalid,
    OutOfRange
}

// Why a file, stream or command-line call failed: `std::fs`, `std::io` and every reader built
// on them fail with this one type, because `?` does not widen an error. Its variants are
// written with the enum's name, as `ParseError`'s are.
export enum IoErrorKind {
    NotFound,
    PermissionDenied,
    InvalidData,
    Other
}

// `message` is written for a person: what was being done, to which file, and the system's
// reason.
@derive(Debug)
export struct IoError {
    export kind: IoErrorKind,
    export message: string
}

// The names the compiler implements. Nothing in the language builds a growable buffer or a
// tensor, so each declaration here states a name and `@intrinsic` says the compiler supplies
// the rest: its layout, its methods, and the type of each call. The bodies stay empty. Being
// declared is what makes `std::prelude::Vec` a path and lets `@no_prelude` take the name away.

// Standard output. `print` writes its text and `println` follows it with a newline; either
// takes a `&string` as well.
@intrinsic
export func print(text: string) {}

@intrinsic
export func println(text: string) {}

// The growable collections and text buffer.
@intrinsic
export struct Vec<T> {}

@intrinsic
export struct HashMap<K, V> {}

@intrinsic
export struct BTreeMap<K, V> {}

@intrinsic
export struct StringBuilder {}

// A tensor of element type `T` and shape `S`.
@intrinsic
export struct Tensor<T: Numeric, S> {}

// `einsum("ij,jk->ik", a, b)`: one tensor operand per input term of the subscript string,
// which must be a literal. The result's type is read off the subscripts at each call, which
// no single signature can state.
@intrinsic
export func einsum(subscripts: &string) {}

// The derivable traits. `@derive` writes each of these impls field by field; a program
// may write one by hand instead and name any of them as a bound. The scalars, `string`,
// and a struct carrying the derive implement them with no impl block here.
//
// `Copy` has no methods: it is the promise that a value duplicates instead of moving.
export trait Copy: Clone {}

export trait Clone {
    func clone(&self) -> Self
}

// `{x:?}` renders through this: it appends the value's debug form to `out`.
export trait Debug {
    func fmt_debug(&self, out: &mut StringBuilder)
}

// What a `HashMap` key hashes with. Two values `==` treats as equal must hash alike.
export trait Hashable {
    func hash(&self) -> u64
}

// The numeric families, as bounds for a body generic over its element type: `T: Float`
// gives `x * 2.0` and `.exp()`, `T: Integer` gives `%` and the bitwise operators. The
// compiler implements them for the scalars and nothing else, so no program writes an impl.
export trait Numeric: Copy {
    func zero() -> Self
    func one() -> Self
}

export trait Integer: Numeric {}

export trait Float: Numeric {
    func from_f64(x: f64) -> Self
}

impl Debug for ParseError {
    func fmt_debug(&self, out: &mut StringBuilder) {
        match self {
            ParseError::Empty => out.push_str("Empty"),
            ParseError::Invalid => out.push_str("Invalid"),
            ParseError::OutOfRange => out.push_str("OutOfRange")
        }
    }
}

impl Debug for IoErrorKind {
    func fmt_debug(&self, out: &mut StringBuilder) {
        match self {
            IoErrorKind::NotFound => out.push_str("NotFound"),
            IoErrorKind::PermissionDenied => out.push_str("PermissionDenied"),
            IoErrorKind::InvalidData => out.push_str("InvalidData"),
            IoErrorKind::Other => out.push_str("Other")
        }
    }
}

// Total-order wrappers over the floating-point types.
//
// `<` on a raw float is IEEE-754, which is a partial order: NaN compares false against
// everything, including itself. An ordered map keyed on a raw float would therefore be
// able to hold a key it can never find again. These wrappers restore a total order by
// excluding NaN at construction, which is why they are validating structs rather than
// newtypes: a newtype has no construction-time hook. They implement `Comparable`, so
// they are ordered-map keys; hashing a float has no representation-independent answer,
// so they deliberately do not implement `Hashable`.
@derive(Copy, Clone)
export struct OrderedF32 {
    export value: f32
}

impl OrderedF32 {
    func new(value: f32) -> OrderedF32 {
        if value.is_nan() {
            panic("OrderedF32 cannot hold NaN")
        }
        OrderedF32 { value: value }
    }
}

impl PartialEq for OrderedF32 {
    func eq(&self, rhs: &OrderedF32) -> bool {
        self.value == rhs.value
    }
    func ne(&self, rhs: &OrderedF32) -> bool {
        self.value != rhs.value
    }
}

impl Comparable for OrderedF32 {
    func lt(&self, rhs: &OrderedF32) -> bool {
        self.value < rhs.value
    }
    func le(&self, rhs: &OrderedF32) -> bool {
        self.value <= rhs.value
    }
    func gt(&self, rhs: &OrderedF32) -> bool {
        self.value > rhs.value
    }
    func ge(&self, rhs: &OrderedF32) -> bool {
        self.value >= rhs.value
    }
}

@derive(Copy, Clone)
export struct OrderedF64 {
    export value: f64
}

impl OrderedF64 {
    func new(value: f64) -> OrderedF64 {
        if value.is_nan() {
            panic("OrderedF64 cannot hold NaN")
        }
        OrderedF64 { value: value }
    }
}

impl PartialEq for OrderedF64 {
    func eq(&self, rhs: &OrderedF64) -> bool {
        self.value == rhs.value
    }
    func ne(&self, rhs: &OrderedF64) -> bool {
        self.value != rhs.value
    }
}

impl Comparable for OrderedF64 {
    func lt(&self, rhs: &OrderedF64) -> bool {
        self.value < rhs.value
    }
    func le(&self, rhs: &OrderedF64) -> bool {
        self.value <= rhs.value
    }
    func gt(&self, rhs: &OrderedF64) -> bool {
        self.value > rhs.value
    }
    func ge(&self, rhs: &OrderedF64) -> bool {
        self.value >= rhs.value
    }
}

// The iteration protocol `for` desugars against.
//
// `for x in e` calls `e.into_iter()` once and then `.next()` until it answers
// `None`. A type implementing `Iterator` is its own iterator: the compiler uses it
// directly rather than demanding a second, identical `IntoIterator` impl, which is
// the blanket `impl<I: Iterator> IntoIterator for I` written as a rule because a
// blanket impl is not yet expressible here.
//
// `type Iter` carries no `: Iterator` bound: a bound on an associated-type
// DECLARATION has no syntax yet, so the constraint is enforced where the loop is
// built, by requiring the returned type to have a `next`.
export trait Iterator {
    type Item
    func next(&mut self) -> Option<Self::Item>
}

export trait IntoIterator {
    type Item
    type Iter
    func into_iter(self) -> Self::Iter
}

// The adapters `.map(f)`, `.filter(p)` and `.enumerate()` build over any `Iterator`.
//
// The compiler builds these literals itself when an iterator has no method of that name, so
// the fields stay private. They are not default methods on `Iterator`: one returning
// `Filter<Self, ...>` would make the whole `Iterator` impl of `Filter` name a larger
// instance of itself, so a nested adapter would get its `next` only on use, and an
// implicit use inside the adapter's own methods would miss it. Each type carries its
// element type `A` as a parameter, because a field cannot name the associated type
// `I::Item`.
//
// The function is `mut`, so a closure that writes what it captured can drive the adapter.
// It is called through `&mut self` and never through a shared borrow.
export struct Map<I, A, B> {
    inner: I,
    f: mut (A) -> B
}

impl<I: Iterator<Item = A>, A, B> Iterator for Map<I, A, B> {
    type Item = B
    func next(&mut self) -> Option<B> {
        match self.inner.next() {
            Option::Some(value) => Option::Some((self.f)(value)),
            Option::None => Option::None
        }
    }
}

// The predicate takes a borrow: the element it accepts is still the one `next` returns.
export struct Filter<I, A> {
    inner: I,
    keep: mut (&A) -> bool
}

impl<I: Iterator<Item = A>, A> Iterator for Filter<I, A> {
    type Item = A
    func next(&mut self) -> Option<A> {
        loop {
            match self.inner.next() {
                Option::Some(value) => {
                    if (self.keep)(&value) {
                        break Option::Some(value)
                    }
                }
                Option::None => { break Option::None }
            }
        }
    }
}

// The position counts what this adapter has yielded, from zero.
export struct Enumerate<I, A> {
    inner: I,
    position: u64
}

impl<I: Iterator<Item = A>, A> Iterator for Enumerate<I, A> {
    type Item = (u64, A)
    func next(&mut self) -> Option<(u64, A)> {
        match self.inner.next() {
            Option::Some(value) => {
                val at = self.position
                self.position += 1
                Option::Some((at, value))
            }
            Option::None => Option::None
        }
    }
}

// `it.step(n)` on an iterator with no `step` of its own: the first element, then every `n`th
// after it, the walk a range's `Step` takes. The compiler checks `n` at the call, so `stride`
// is at least one here.
//
// ponytail: skips by calling `next` `stride - 1` times, so a stride over `Iter` costs a step
// per element skipped; a protocol method that skips several at once (Rust's `nth`) if a
// large stride over a container ever matters.
export struct StepBy<I, A> {
    inner: I,
    stride: u64,
    started: bool
}

impl<I: Iterator<Item = A>, A> Iterator for StepBy<I, A> {
    type Item = A
    func next(&mut self) -> Option<A> {
        if self.started {
            mut skip = self.stride - 1
            while skip > 0 {
                match self.inner.next() {
                    Option::Some(_) => {}
                    Option::None => { return Option::None }
                }
                skip -= 1
            }
        }
        self.started = true
        self.inner.next()
    }
}

// The value `start..end` and `start..=end` build outside a `for` head: the integers
// from `start` up to `end`, which `inclusive` says whether to reach.
//
// The walk is written against two prelude-private intrinsics on the element type,
// because a generic body has no integer arithmetic yet: `x.__to_u64()` is `x as u64`
// (sign-extended), and `x.__offset(k)` adds `k` to `x` modulo the type's width. The
// distance between two values of any integer type fits a `u64` that way, so a walk to
// the type's last value never steps past it. Only integer bounds build a `Range`.
//
// `stride` and `reversed` are what `.step(n)` and `.rev()` set before handing the walk
// on as a `Step` or `Rev`; `done` marks an inclusive walk that has yielded its last
// value, which no bound can say once `start` has reached the type's maximum.
export struct Range<T> {
    start: T,
    end: T,
    inclusive: bool,
    stride: u64,
    reversed: bool,
    done: bool
}

impl<T: Comparable + Copy> Iterator for Range<T> {
    type Item = T
    func next(&mut self) -> Option<T> {
        if self.done || self.end < self.start || (!self.inclusive && !(self.start < self.end)) {
            self.done = true
            return Option::None
        }
        // The offset of the walk's last value from `start`.
        mut last = self.end.__to_u64().wrapping_sub(self.start.__to_u64())
        if !self.inclusive {
            last -= 1
        }
        val value = if self.reversed { self.start.__offset(last) } else { self.start }
        if last < self.stride {
            self.done = true
        } else if self.reversed {
            self.end = self.start.__offset(last - self.stride)
            self.inclusive = true
        } else {
            self.start = self.start.__offset(self.stride)
        }
        Option::Some(value)
    }
}

impl<T: Comparable + Copy> Range<T> {
    // The same values from the top down. What has been walked stays walked.
    func rev(self) -> Rev<T> {
        mut range = self
        range.reversed = true
        Rev { range: range }
    }
    // Every `n`th value, counting from the first. `n` has the element type, as the
    // `for`-head form's has, so its zero is reached through the intrinsics: `n` plus
    // its own negation. The check is the one a head's `.step(n)` makes where its loop
    // starts.
    func step(self, n: T) -> Step<T> {
        val zero = n.__offset((0 as u64).wrapping_sub(n.__to_u64()))
        if n <= zero {
            panic("range step must be positive")
        }
        mut range = self
        range.stride = n.__to_u64()
        Step { range: range }
    }
}

// `range.rev()`: a `Range` walked from its last value down.
export struct Rev<T> {
    range: Range<T>
}

impl<T: Comparable + Copy> Iterator for Rev<T> {
    type Item = T
    func next(&mut self) -> Option<T> {
        self.range.next()
    }
}

impl<T: Comparable + Copy> Rev<T> {
    // Every `n`th value of the downward walk, from the last one.
    func step(self, n: T) -> Step<T> {
        self.range.step(n)
    }
}

// `range.step(n)` and `range.rev().step(n)`. It has no `.rev()`: striding down from the
// top visits different values than reversing an upward stride, and only the first is
// written `.rev().step(n)`.
export struct Step<T> {
    range: Range<T>
}

impl<T: Comparable + Copy> Iterator for Step<T> {
    type Item = T
    func next(&mut self) -> Option<T> {
        self.range.next()
    }
}

// The iterator `string.chars()` hands out: a cursor over one borrowed string's
// Unicode scalar values.
//
// The text is borrowed, never owned, so walking a string neither copies nor consumes
// it. `.chars()` is the only way to build one: the fields are private, and the
// compiler fills them in.
export struct Chars {
    source: &string,
    offset: u64
}

impl Iterator for Chars {
    type Item = char
    func next(&mut self) -> Option<char> {
        if self.offset >= self.source.len() {
            return Option::None
        }
        val scalar = self.source.__char_at(self.offset)
        // UTF-8 spends as many bytes on a scalar as its magnitude needs, so the step
        // to the next code point follows from the value just decoded and costs no
        // second pass over the text. This is what keeps a step O(1).
        val code = scalar as u32
        mut width: u64 = 1
        if code >= 128 {
            width = 2
        }
        if code >= 2048 {
            width = 3
        }
        if code >= 65536 {
            width = 4
        }
        self.offset += width
        Option::Some(scalar)
    }
}

// The iterators `text.lines()` and `text.split(sep)` hand out: each piece of one borrowed
// string as a `&string` view into it, so splitting copies nothing. As with `Chars`, the
// fields are private and the compiler fills them in.
//
// Both walk the text one code point at a time through a `Chars` cursor, so every offset
// they cut at is a scalar boundary and `.slice` never lands inside one.
export struct Lines<'a> {
    source: &'a string,
    start: u64
}

impl<'a> Iterator for Lines<'a> {
    type Item = &'a string
    // A line ends at `\n`, and a `\r` just before it goes with it. Text that ends in a
    // newline has no empty line after it, so `"a\n"` is one line and `""` is none.
    func next(&mut self) -> Option<&'a string> {
        val length = self.source.len()
        val first = self.start
        if first >= length {
            return Option::None
        }
        mut cursor = Chars { source: self.source, offset: first }
        mut carriage = false
        while cursor.offset < length {
            val at = cursor.offset
            val code = self.source.__char_at(at)
            cursor.next()
            if code == '\n' {
                self.start = cursor.offset
                val end = if carriage { at - 1 } else { at }
                return Option::Some(self.source.slice(first..end))
            }
            carriage = code == '\r'
        }
        self.start = length
        Option::Some(self.source.slice(first..length))
    }
}

// Every piece between two occurrences of `separator`, empty ones included: `"a,,b"` split
// on `","` is `"a"`, `""`, `"b"`, and `""` is one empty piece. `done` marks the last piece
// handed out, which no offset can say once the text ends in a separator.
export struct Split<'a> {
    source: &'a string,
    separator: &'a string,
    start: u64,
    done: bool
}

impl<'a> Iterator for Split<'a> {
    type Item = &'a string
    func next(&mut self) -> Option<&'a string> {
        if self.done {
            return Option::None
        }
        val wanted = self.separator.len()
        if wanted == 0 {
            panic("split separator is empty")
        }
        val length = self.source.len()
        val first = self.start
        // ponytail: a match is tried at every code point, O(text * separator) in the worst
        // case; a byte search intrinsic (`memmem`-like) if long separators ever matter.
        mut scan = Chars { source: self.source, offset: first }
        while scan.offset < length {
            val at = scan.offset
            // Equal scalars have equal widths, so the two cursors stay in step.
            mut text = Chars { source: self.source, offset: at }
            mut sought = Chars { source: self.separator, offset: 0 }
            mut matched = true
            while matched && sought.offset < wanted {
                val expected = self.separator.__char_at(sought.offset)
                matched = text.offset < length && self.source.__char_at(text.offset) == expected
                text.next()
                sought.next()
            }
            if matched {
                self.start = text.offset
                return Option::Some(self.source.slice(first..at))
            }
            scan.next()
        }
        self.done = true
        Option::Some(self.source.slice(first..length))
    }
}

// The iterator `.iter()` hands out over an array, a slice or a `Vec`: a cursor over a
// borrow of the elements, yielding each one as `&T`.
//
// The borrow is what keeps the walk from copying or consuming the container, and what
// keeps the container from changing while the iterator lives. As with `Chars`, the
// fields are private and the compiler fills them in.
//
// `position` counts the elements taken from the end `reversed` names (the front when it is
// clear), so the forward walk is a plain cursor. `.rev()` narrows `items` to what is left
// and flips the direction, so it walks the rest from the other end and returns the same type.
export struct Iter<'a, T> {
    items: &'a [T],
    position: u64,
    reversed: bool
}

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = &'a T
    func next(&mut self) -> Option<&'a T> {
        val length = self.items.len()
        if self.position >= length {
            return Option::None
        }
        val at = self.position
        self.position = at + 1
        if self.reversed {
            return Option::Some(&self.items[length - 1 - at])
        }
        Option::Some(&self.items[at])
    }
}

impl<'a, T> Iter<'a, T> {
    // The elements not yet walked, from the other end.
    func rev(self) -> Iter<'a, T> {
        val length = self.items.len()
        val left = match self.reversed {
            true => self.items.slice(0..length - self.position),
            false => self.items.slice(self.position..length)
        }
        Iter { items: left, position: 0, reversed: !self.reversed }
    }
}

// `m.keys()` and `m.values()` written outside a `for` head: cursors over a borrowed map's
// entries, yielding `&K` or `&V`. A `HashMap` scatters its entries across its slots and a
// `BTreeMap` keeps them sorted in a dense prefix, so a field can hold only one of the two
// and each map has its own pair. A `BTreeMap` view walks in ascending key order.
//
// A map's slots have no surface in the language, so the walk steps with intrinsics
// private to the prelude: `__slot_count()` is how many slots to visit, `__slot_live(i)`
// whether hashed slot `i` holds an entry, and `__key_at(i)` / `__value_at(i)` borrow its
// key or value.
export struct HashKeys<'a, K, V> {
    map: &'a HashMap<K, V>,
    slot: u64
}

impl<'a, K, V> Iterator for HashKeys<'a, K, V> {
    type Item = &'a K
    func next(&mut self) -> Option<&'a K> {
        while self.slot < self.map.__slot_count() {
            val at = self.slot
            self.slot = at + 1
            if self.map.__slot_live(at) {
                return Option::Some(self.map.__key_at(at))
            }
        }
        Option::None
    }
}

export struct HashValues<'a, K, V> {
    map: &'a HashMap<K, V>,
    slot: u64
}

impl<'a, K, V> Iterator for HashValues<'a, K, V> {
    type Item = &'a V
    func next(&mut self) -> Option<&'a V> {
        while self.slot < self.map.__slot_count() {
            val at = self.slot
            self.slot = at + 1
            if self.map.__slot_live(at) {
                return Option::Some(self.map.__value_at(at))
            }
        }
        Option::None
    }
}

export struct BTreeKeys<'a, K, V> {
    map: &'a BTreeMap<K, V>,
    slot: u64
}

impl<'a, K, V> Iterator for BTreeKeys<'a, K, V> {
    type Item = &'a K
    func next(&mut self) -> Option<&'a K> {
        if self.slot >= self.map.__slot_count() {
            return Option::None
        }
        val at = self.slot
        self.slot = at + 1
        Option::Some(self.map.__key_at(at))
    }
}

export struct BTreeValues<'a, K, V> {
    map: &'a BTreeMap<K, V>,
    slot: u64
}

impl<'a, K, V> Iterator for BTreeValues<'a, K, V> {
    type Item = &'a V
    func next(&mut self) -> Option<&'a V> {
        if self.slot >= self.map.__slot_count() {
            return Option::None
        }
        val at = self.slot
        self.slot = at + 1
        Option::Some(self.map.__value_at(at))
    }
}

// The device a tensor's buffer lives on, and the argument `tensor.to(device)` takes.
//
// The backend finds the host variant by its name and treats every other variant as a
// GPU whose index is its one payload field, so renaming `CPU` or reshaping `GPU`
// breaks every transfer.
export enum Device {
    CPU,
    GPU(i32)
}

// A seeded generator of random numbers: Philox 4x32 with 10 rounds, a counter-based generator
// whose output is a pure function of its key (the seed), a stream number and a position. Every
// draw reads the block at the current position and moves one position on; a tensor fill
// (`Tensor::random_normal`, `Tensor::random_uniform`) gives element `i` the block at the
// position plus `i` and moves past all of them.
//
// The compiler reads the three fields of a `&mut Rng` a fill is handed by position, so their
// order is part of the backend's contract. `__philox` is the draw itself, emitted inline: the
// low 64 bits of the block at (key, stream, position).
//
// Not `Copy`: drawing takes `&mut`, so two consumers share numbers only through a `.clone()`.
@derive(Clone)
export struct Rng {
    key: u64,
    stream: u64,
    position: u64
}

impl Rng {
    func seed(seed: u64) -> Rng {
        Rng { key: seed, stream: 0, position: 0 }
    }

    // The generator at the point `state()` recorded.
    func from_state(state: (u64, u64, u64)) -> Rng {
        Rng { key: state.0, stream: state.1, position: state.2 }
    }

    // The seed, the stream number and the position.
    func state(&self) -> (u64, u64, u64) {
        (self.key, self.stream, self.position)
    }

    // An independent generator: the same key on a stream numbered by the draw at this
    // generator's position, which it moves past. Distinct streams never share a block, and
    // two splits land on one stream with probability 2^-64.
    func split(&mut self) -> Rng {
        val stream = __philox(self.key, self.stream, self.position)
        self.position = self.position.wrapping_add(1)
        Rng { key: self.key, stream: stream, position: 0 }
    }

    // A uniform `f64` in `[0, 1)`: the draw's top 53 bits, a multiple of 2^-53.
    func uniform(&mut self) -> f64 {
        val bits = __philox(self.key, self.stream, self.position)
        self.position = self.position.wrapping_add(1)
        bits.shr(11) as f64 / 9007199254740992.0
    }

    // `0..n` in a random order, as the `i32` indices a tensor is indexed by: Fisher-Yates from
    // the top, taking `n - 1` draws. Position `k` swaps with one below it chosen as the draw
    // modulo `k + 1`, whose bias is below 2^-33 for every length an `i32` can index.
    func permutation(&mut self, n: u64) -> Tensor<i32, [?]> {
        if n > 2147483647 {
            panic("a permutation is indexed by `i32`, so its length is at most 2^31 - 1")
        }
        mut order = Tensor::<i32, [?]>::zeros(dims: [n])
        mut at: u64 = 0
        while at < n {
            order[at] = at as i32
            at += 1
        }
        while at > 1 {
            val pick = __philox(self.key, self.stream, self.position) % at
            self.position = self.position.wrapping_add(1)
            at -= 1
            val held = order[at]
            order[at] = order[pick]
            order[pick] = held
        }
        order
    }
}

// The arena a `pool` block allocates from, as a type a pool-aware constructor can
// name. It carries the arena's mark and nothing else: a program never builds one,
// and the only thing it is useful for is being handed to `register_with_pool`.
export struct PoolHandle {
    id: u64
}

// The opt-in that lets a type holding an external resource live in a `pool`.
//
// A pool releases its arena in one store at the closing brace, so it cannot run an
// arbitrary destructor per object without giving up the O(1) free. A type that owns
// only memory needs no destructor and is allowed in a pool as it stands; a type that
// implements `Drop` and nothing else is rejected from one. Implementing `PoolAware` is
// how such a type says its release can be batched: it registers its handle with the
// arena at construction, and the arena releases every registered handle in one sweep
// at pool exit, in reverse registration order so a resource is never released before
// something queued on it.
export trait PoolAware {
    func register_with_pool(&self, arena: &PoolHandle)
    func bulk_release(&mut self)
}
