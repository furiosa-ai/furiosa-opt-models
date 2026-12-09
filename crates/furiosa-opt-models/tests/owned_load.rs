use furiosa_opt_models::load::{Context, Load, Named};
use furiosa_opt_models::modules::lora::{GateUp, Term};
use furiosa_opt_models::ops::linear::Affine;

struct Source(u8);
struct Target(u8);

impl Load<Source> for Target {
    fn load(
        _: &mut Context<'_>,
        Source(value): Source,
    ) -> Result<Self, furiosa_opt_models::load::LoadError> {
        Ok(Self(value))
    }
}

fn assert_load<From, To: Load<From>>() {}

#[test]
fn owned_tree_load_moves_non_clone_leaves() {
    type HostTree = Named<"root", ([Source; 1], Term<Source, Source>)>;
    type TargetTree = Named<"root", ([Target; 1], Term<Target, Target>)>;

    let host: HostTree = Named((
        [Source(1)],
        Term {
            lora_a: Affine::new(Source(2), ()),
            lora_b: Affine::new(Source(3), ()),
        },
    ));
    let target: TargetTree = Load::load(&mut Context::new(None), host).unwrap();

    assert_eq!(target.0.0[0].0, 1);
    assert_eq!(target.0.1.lora_a.weight.0, 2);
    assert_eq!(target.0.1.lora_b.weight.0, 3);
    assert_load::<GateUp<Term<Source, Source>>, GateUp<Term<Target, Target>>>();
}
