//! Dual-stream layers: two streams share one joint attention and keep their own modulated
//! feed-forward.

use super::Modulated;
use crate::Module;
use furiosa_opt_std::prelude::{Device, DeviceSend};

/// Leaves the updated image stream unchanged when a dual-stream layer has no extra stage.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct DropExtra;

impl<X, Extra> Module<(X, Extra)> for DropExtra {
    type Output = X;

    fn forward(&self, _: &mut Device, (hidden, _): (X, Extra)) -> X {
        hidden
    }
}

/// One stream's modulation, norms, feed-forward and gate in a dual-stream layer.
#[derive(DeviceSend)]
pub struct Stream<Modulation, Norm, FeedForward, Gate> {
    pub modulation: Modulation,
    pub norms: [Norm; 2],
    pub feedforward: FeedForward,
    pub gate: Gate,
}

/// Updates two streams through one joint attention, then a modulated feed-forward per stream.
#[derive(DeviceSend)]
pub struct Dual<Left, Right, Attention, Extra = DropExtra> {
    pub streams: (Left, Right),
    pub attention: Attention,
    pub extra: Extra,
}

impl<
    'e,
    X,
    Y,
    E,
    S: Copy,
    LM,
    LG,
    RM,
    RG,
    LeftModulation,
    LeftNorm,
    LeftFeedForward,
    LeftGate,
    RightModulation,
    RightNorm,
    RightFeedForward,
    RightGate,
    Attention,
    Extra,
    Env: Copy,
> Module<((X, Y), (&'e E, (Env, S)))>
    for Dual<
        Stream<LeftModulation, LeftNorm, LeftFeedForward, LeftGate>,
        Stream<RightModulation, RightNorm, RightFeedForward, RightGate>,
        Attention,
        Extra,
    >
where
    LeftModulation: Module<&'e E, Output = ((LM, LG), (LM, LG))>,
    LeftNorm: for<'x, 'm> Module<(&'x X, &'m LM), Output = X>,
    LeftFeedForward: for<'x> Module<&'x X, Output = X>,
    LeftGate: for<'a, 'b, 'g> Module<(&'a X, &'b X, &'g LG), Output = X>,
    RightModulation: Module<&'e E, Output = ((RM, RG), (RM, RG))>,
    RightNorm: for<'y, 'm> Module<(&'y Y, &'m RM), Output = Y>,
    RightFeedForward: for<'y> Module<&'y Y, Output = Y>,
    RightGate: for<'a, 'b, 'g> Module<(&'a Y, &'b Y, &'g RG), Output = Y>,
    Attention: for<'a> Module<(&'a (X, Y), Env), Output = (X, Y)>,
    Extra: for<'a, 'b> Module<(X, (&'a X, &'b E, S)), Output = X>,
{
    type Output = (X, Y);

    fn forward(
        &self,
        device: &mut Device,
        ((left, right), (condition, (env, extra))): ((X, Y), (&'e E, (Env, S))),
    ) -> Self::Output {
        let (image, text) = &self.streams;
        let ((ln1, lg1), (ln2, lg2)) = image.modulation.forward(&mut *device, condition);
        let ((rn1, rg1), (rn2, rg2)) = text.modulation.forward(&mut *device, condition);
        let normalized = (
            image.norms[0].forward(&mut *device, (&left, &ln1)),
            text.norms[0].forward(&mut *device, (&right, &rn1)),
        );
        let (attention, context) = self.attention.forward(&mut *device, (&normalized, env));
        let updated = image.gate.forward(&mut *device, (&left, &attention, &lg1));
        let left = self
            .extra
            .forward(&mut *device, (updated, (&left, condition, extra)));
        let right = text.gate.forward(&mut *device, (&right, &context, &rg1));
        let left = Modulated(&image.norms[1], &image.feedforward, &image.gate)
            .forward(&mut *device, (&left, (&ln2, &lg2)));
        let right = Modulated(&text.norms[1], &text.feedforward, &text.gate)
            .forward(device, (&right, (&rn2, &rg2)));
        (left, right)
    }
}

/// The env holds the condition, the joint attention's context and the extra stage's operand; the
/// state holds the attention and extra slots.
impl<
    's,
    'e,
    X,
    Y,
    E,
    S: Copy,
    LM,
    LG,
    RM,
    RG,
    AttentionState,
    ExtraState,
    LeftModulation,
    LeftNorm,
    LeftFeedForward,
    LeftGate,
    RightModulation,
    RightNorm,
    RightFeedForward,
    RightGate,
    Attention,
    Extra,
    Env: Copy,
>
    Module<(
        (X, Y),
        (&'e E, (Env, S)),
        &'s mut (AttentionState, ExtraState),
    )>
    for Dual<
        Stream<LeftModulation, LeftNorm, LeftFeedForward, LeftGate>,
        Stream<RightModulation, RightNorm, RightFeedForward, RightGate>,
        Attention,
        Extra,
    >
where
    LeftModulation: Module<&'e E, Output = ((LM, LG), (LM, LG))>,
    LeftNorm: for<'x, 'm> Module<(&'x X, &'m LM), Output = X>,
    LeftFeedForward: for<'x> Module<&'x X, Output = X>,
    LeftGate: for<'a, 'b, 'g> Module<(&'a X, &'b X, &'g LG), Output = X>,
    RightModulation: Module<&'e E, Output = ((RM, RG), (RM, RG))>,
    RightNorm: for<'y, 'm> Module<(&'y Y, &'m RM), Output = Y>,
    RightFeedForward: for<'y> Module<&'y Y, Output = Y>,
    RightGate: for<'a, 'b, 'g> Module<(&'a Y, &'b Y, &'g RG), Output = Y>,
    Attention: for<'a> Module<(&'a (X, Y), Env, &'s mut AttentionState), Output = (X, Y)>,
    Extra: for<'a, 'b> Module<((X, (&'a X, &'b E, S)), Env, &'s mut ExtraState), Output = X>,
{
    type Output = (X, Y);

    fn forward(
        &self,
        device: &mut Device,
        ((left, right), (condition, (env, extra)), (attention, extra_state)): (
            (X, Y),
            (&'e E, (Env, S)),
            &'s mut (AttentionState, ExtraState),
        ),
    ) -> Self::Output {
        let (image, text) = &self.streams;
        let ((ln1, lg1), (ln2, lg2)) = image.modulation.forward(&mut *device, condition);
        let ((rn1, rg1), (rn2, rg2)) = text.modulation.forward(&mut *device, condition);
        let normalized = (
            image.norms[0].forward(&mut *device, (&left, &ln1)),
            text.norms[0].forward(&mut *device, (&right, &rn1)),
        );
        let (attention, context) = self
            .attention
            .forward(&mut *device, (&normalized, env, attention));
        let updated = image.gate.forward(&mut *device, (&left, &attention, &lg1));
        let left = self.extra.forward(
            &mut *device,
            ((updated, (&left, condition, extra)), env, extra_state),
        );
        let right = text.gate.forward(&mut *device, (&right, &context, &rg1));
        let left = Modulated(&image.norms[1], &image.feedforward, &image.gate)
            .forward(&mut *device, (&left, (&ln2, &lg2)));
        let right = Modulated(&text.norms[1], &text.feedforward, &text.gate)
            .forward(device, (&right, (&rn2, &rg2)));
        (left, right)
    }
}

/// The final joint layer reads text keys and values but does not update the text stream.
#[derive(DeviceSend)]
pub struct JointFinal<
    Modulation,
    ImageNorm,
    TextNorm,
    Attention,
    FeedForward,
    Gate,
    Extra = DropExtra,
> {
    pub modulation: Modulation,
    pub image_norms: [ImageNorm; 2],
    pub text_norm: TextNorm,
    pub attention: Attention,
    pub feedforward: FeedForward,
    pub gate: Gate,
    pub extra: Extra,
}

impl<
    'e,
    X,
    Y,
    E,
    S: Copy,
    M,
    G,
    Modulation,
    ImageNorm,
    TextNorm,
    Attention,
    FeedForward,
    Gate,
    Extra,
    Env: Copy,
> Module<(&(X, Y), (&'e E, (Env, S)))>
    for JointFinal<Modulation, ImageNorm, TextNorm, Attention, FeedForward, Gate, Extra>
where
    Modulation: Module<&'e E, Output = ((M, G), (M, G))>,
    ImageNorm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    TextNorm: for<'a, 'b> Module<(&'a Y, &'b E), Output = Y>,
    Attention: for<'a> Module<(&'a (X, Y), Env), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
    Extra: for<'a, 'b> Module<(X, (&'a X, &'b E, S)), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((image, text), (condition, (env, extra))): (&(X, Y), (&'e E, (Env, S))),
    ) -> X {
        let ((attention_norm, attention_gate), (mlp_norm, mlp_gate)) =
            self.modulation.forward(&mut *device, condition);
        let normalized = (
            self.image_norms[0].forward(&mut *device, (image, &attention_norm)),
            self.text_norm.forward(&mut *device, (text, condition)),
        );
        let attention = self.attention.forward(&mut *device, (&normalized, env));
        let hidden = self
            .gate
            .forward(&mut *device, (image, &attention, &attention_gate));
        let hidden = self
            .extra
            .forward(&mut *device, (hidden, (image, condition, extra)));
        Modulated(&self.image_norms[1], &self.feedforward, &self.gate)
            .forward(device, (&hidden, (&mlp_norm, &mlp_gate)))
    }
}

/// The env holds the condition, the joint attention's context and the extra stage's operand; the
/// state holds the attention and extra slots.
impl<
    's,
    'e,
    X,
    Y,
    E,
    S: Copy,
    M,
    G,
    AttentionState,
    ExtraState,
    Modulation,
    ImageNorm,
    TextNorm,
    Attention,
    FeedForward,
    Gate,
    Extra,
    Env: Copy,
>
    Module<(
        &(X, Y),
        (&'e E, (Env, S)),
        &'s mut (AttentionState, ExtraState),
    )> for JointFinal<Modulation, ImageNorm, TextNorm, Attention, FeedForward, Gate, Extra>
where
    Modulation: Module<&'e E, Output = ((M, G), (M, G))>,
    ImageNorm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    TextNorm: for<'a, 'b> Module<(&'a Y, &'b E), Output = Y>,
    Attention: for<'a> Module<(&'a (X, Y), Env, &'s mut AttentionState), Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
    Extra: for<'a, 'b> Module<((X, (&'a X, &'b E, S)), Env, &'s mut ExtraState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        ((image, text), (condition, (env, extra)), (attention, extra_state)): (
            &(X, Y),
            (&'e E, (Env, S)),
            &'s mut (AttentionState, ExtraState),
        ),
    ) -> X {
        let ((attention_norm, attention_gate), (mlp_norm, mlp_gate)) =
            self.modulation.forward(&mut *device, condition);
        let normalized = (
            self.image_norms[0].forward(&mut *device, (image, &attention_norm)),
            self.text_norm.forward(&mut *device, (text, condition)),
        );
        let attention = self
            .attention
            .forward(&mut *device, (&normalized, env, attention));
        let hidden = self
            .gate
            .forward(&mut *device, (image, &attention, &attention_gate));
        let hidden = self.extra.forward(
            &mut *device,
            ((hidden, (image, condition, extra)), env, extra_state),
        );
        Modulated(&self.image_norms[1], &self.feedforward, &self.gate)
            .forward(device, (&hidden, (&mlp_norm, &mlp_gate)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    type Trace = RefCell<Vec<&'static str>>;

    struct Modulation<'t>(&'static str, ((i32, i32), (i32, i32)), &'t Trace);

    impl Module<&i32> for Modulation<'_> {
        type Output = ((i32, i32), (i32, i32));

        fn forward(&self, _: &mut Device, _: &i32) -> Self::Output {
            self.2.borrow_mut().push(self.0);
            self.1
        }
    }

    struct Norm<'t>(&'static str, &'t Trace);

    impl Module<(&i32, &i32)> for Norm<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, norm): (&i32, &i32)) -> i32 {
            self.1.borrow_mut().push(self.0);
            hidden + norm
        }
    }

    struct Mlp<'t>(&'static str, &'t Trace);

    impl Module<&i32> for Mlp<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, hidden: &i32) -> i32 {
            self.1.borrow_mut().push(self.0);
            hidden * 2
        }
    }

    struct Gate<'t>(&'static str, &'t Trace);

    impl Module<(&i32, &i32, &i32)> for Gate<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, branch, gate): (&i32, &i32, &i32)) -> i32 {
            self.1.borrow_mut().push(self.0);
            hidden + branch * gate
        }
    }

    struct Attention<'t>(&'t Trace);

    impl Module<(&(i32, i32), ())> for Attention<'_> {
        type Output = (i32, i32);

        fn forward(&self, _: &mut Device, ((left, right), ()): (&(i32, i32), ())) -> Self::Output {
            self.0.borrow_mut().push("attention");
            (left + right, left - right)
        }
    }

    struct Extra<'t>(&'t Trace);

    impl Module<(i32, (&i32, &i32, i32))> for Extra<'_> {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            (hidden, (original, condition, extra)): (i32, (&i32, &i32, i32)),
        ) -> i32 {
            self.0.borrow_mut().push("extra");
            hidden + original + condition + extra
        }
    }

    /// Joint attention observes both normalized streams before either residual is updated.
    #[test]
    fn preserves_joint_updates() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let model = Dual {
            streams: (
                Stream {
                    modulation: Modulation("left modulation", ((10, 2), (20, 3)), trace),
                    norms: [Norm("left norm", trace), Norm("left norm", trace)],
                    feedforward: Mlp("left mlp", trace),
                    gate: Gate("left gate", trace),
                },
                Stream {
                    modulation: Modulation("right modulation", ((30, 5), (40, 7)), trace),
                    norms: [Norm("right norm", trace), Norm("right norm", trace)],
                    feedforward: Mlp("right mlp", trace),
                    gate: Gate("right gate", trace),
                },
            ),
            attention: Attention(trace),
            extra: Extra(trace),
        };
        assert_eq!(model.forward(device, ((2, 3), (&1, ((), 4)))), (813, -970));
        assert_eq!(
            *trace.borrow(),
            [
                "left modulation",
                "right modulation",
                "left norm",
                "right norm",
                "attention",
                "left gate",
                "extra",
                "right gate",
                "left norm",
                "left mlp",
                "left gate",
                "right norm",
                "right mlp",
                "right gate",
            ]
        );
    }
}
