import furiosa_opt_engine as engine


def test_model_namespaces_expose_native_pipelines_and_shared_output() -> None:
    models = (engine.diffusion.minimax_h3, engine.diffusion.wan)
    assert all(callable(model.Pipeline.check) for model in models)
    assert all(callable(model.Pipeline.load) for model in models)
    assert all(callable(model.Pipeline.generate) for model in models)
    assert engine.diffusion.minimax_h3.Pipeline is engine.diffusion._native.H3Pipeline
    assert engine.diffusion.wan.Pipeline is engine.diffusion._native.WanPipeline
    assert engine.diffusion.GenerationOutput is engine.diffusion._native.GenerationOutput
    assert engine.diffusion.minimax_h3.GenerationOutput is engine.diffusion.GenerationOutput
    assert engine.diffusion.wan.GenerationOutput is engine.diffusion.GenerationOutput


def test_diffusion_public_package_is_exported_from_engine() -> None:
    assert engine.diffusion.__name__ == "furiosa_opt_engine.diffusion"
    assert "diffusion" in engine.__all__
    assert "_diffusion" not in engine.__all__
