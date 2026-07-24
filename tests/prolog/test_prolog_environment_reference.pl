:- use_module(library(iso_ext)).

run_prolog_environment_reference :-
    findall(Button, button(Button), Buttons),
    must(
        Buttons = [noop, up, down, left, right, a, b, start, select],
        canonical_button_order
    ),
    must(buttons(Buttons), buttons_list),
    must(
        predicate_manual(
            start/1,
            "start(+StatePath) is det.",
            _,
            _
        ),
        start_1_manual
    ),
    must(
        predicate_manual(
            start/2,
            "start(+StatePath, +RunDir) is det.",
            _,
            _
        ),
        automatic_start_2_manual
    ),
    must(
        predicate_manual(
            load_policy/1,
            "load_policy(+RunDir) is det.",
            _,
            _
        ),
        automatic_load_policy_1_manual
    ),
    must(
        predicate_manual(
            press_button/2,
            "press_button(+Buttons, +DurationMs) is det.",
            _,
            _
        ),
        press_button_manual
    ),
    must(
        predicate_manual(
            set_framerate/1,
            "set_framerate(+FramesPerSecond) is det.",
            _,
            _
        ),
        set_framerate_manual
    ),
    must(
        predicate_manual(
            framerate/1,
            "framerate(-FramesPerSecond) is det.",
            _,
            _
        ),
        framerate_manual
    ),
    must(help(press_button/2), interactive_help),
    format("Prolog Zelda prompt reference test passed.~n", []).

must(Goal, Label) :-
    ( call(Goal) ->
        true
    ; throw(error(assertion_failed(Label), run_prolog_environment_reference/0))
    ).

:- initialization(run_prolog_environment_reference).
