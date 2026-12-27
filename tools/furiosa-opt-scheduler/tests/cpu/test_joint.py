from furiosa_opt_scheduler.optimization.csp.joint_modulo import Alternative, Joint, Task


def test_joint_period() -> None:
    """Placement, live copies and shared locks constrain the best compatible engine pair."""
    producer = Task(
        "produce",
        [
            Alternative(500, 1, {"x": 0}, (5,)),
            Alternative(1000, 1, {"x": 1}, (2,)),
            Alternative(1500, 2, {"x": 1}, (2,)),
        ],
        {},
    )
    consumer = Task(
        "consume",
        [Alternative(500, 2, {"x": 0}), Alternative(1500, 1, {"x": 1})],
        {"produce": 0},
    )
    problem = Joint([producer, consumer], (4,))
    result = problem.solve()
    assert result and result.choice == (2, 1)
    assert result.clock.ii == 1500
    assert result.clock.positions["produce"].slots == 2
    assert problem.exclude(result.choice)
    second = problem.solve()
    assert second and second.clock.ii == 2500
