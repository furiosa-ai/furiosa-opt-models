//! The arguments of a pass, in the shape of what it reads and where its output lands.

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::engine::Prefix;

/// A call on one tensor, whose stage function takes its stream alone.
pub struct Alone;

/// A call on a tensor and the operands its stage function takes beside the stream.
pub struct Beside;

/// A call on two tensors that stream in turn, and the operands beside them.
pub(crate) struct Twice;

/// The arguments of a primitive, in the shape of what it reads. They come alone, with the part of a
/// tensor that takes the result, or with the number of rows of that part to write too.
pub(crate) trait Call<Shape> {
    type Inputs;
    type Sink;

    fn split(self) -> (Self::Inputs, Self::Sink);
}

impl<'a, D: Scalar, Chip: M, Cluster: M, Slice: M, Elem: M> Call<Alone>
    for DmTensorView<'a, D, Chip, Cluster, Slice, Elem>
{
    type Inputs = Self;
    type Sink = ();

    fn split(self) -> (Self, ()) {
        (self, ())
    }
}

impl<A, Place> Call<Alone> for (A, Place) {
    type Inputs = A;
    type Sink = Place;

    fn split(self) -> (Self::Inputs, Self::Sink) {
        self
    }
}

impl<A, Place, Row: M> Call<Alone> for (A, Place, Prefix<Row>) {
    type Inputs = A;
    type Sink = (Place, Leading<Row>);

    fn split(self) -> (Self::Inputs, Self::Sink) {
        (self.0, (self.1, Leading::new(self.2.0)))
    }
}

impl<A, Held> Call<Beside> for (A, Held) {
    type Inputs = Self;
    type Sink = ();

    fn split(self) -> (Self::Inputs, Self::Sink) {
        (self, ())
    }
}

impl<A, Held, Place> Call<Beside> for (A, Held, Place) {
    type Inputs = (A, Held);
    type Sink = Place;

    fn split(self) -> (Self::Inputs, Self::Sink) {
        ((self.0, self.1), self.2)
    }
}

impl<A, B, Held> Call<Twice> for (A, B, Held) {
    type Inputs = Self;
    type Sink = ();

    fn split(self) -> (Self::Inputs, Self::Sink) {
        (self, ())
    }
}

impl<A, B, Held, Place> Call<Twice> for (A, B, Held, Place) {
    type Inputs = (A, B, Held);
    type Sink = Place;

    fn split(self) -> (Self::Inputs, Self::Sink) {
        ((self.0, self.1, self.2), self.3)
    }
}

impl<A, B, Held, Place, Row: M> Call<Twice> for (A, B, Held, Place, Prefix<Row>) {
    type Inputs = (A, B, Held);
    type Sink = (Place, Leading<Row>);

    fn split(self) -> (Self::Inputs, Self::Sink) {
        ((self.0, self.1, self.2), (self.3, Leading::new(self.4.0)))
    }
}
