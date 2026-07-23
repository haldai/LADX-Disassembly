:- use_module(library(iso_ext)).

run_manual_prompt_controls :-
    manual_start(Session, First),
    setup_call_cleanup(
        true,
        catch(
            check_manual_prompt_controls(Session, First),
            Error,
            (
                format("Manual prompt control error: ~q~n", [Error]),
                throw(Error)
            )
        ),
        manual_close(Session)
    ),
    format("Manual Prolog prompt control test passed.~n", []),
    !.

check_manual_prompt_controls(Session, First) :-
    format("Manual prompt session started.~n", []),
    must(press_button([up], 50), prompt_single_button),
    must(zelda_current_situation(Session, Second), single_button_situation),
    must(First \= Second, single_button_successor),
    must(press_button([up, a], 100), prompt_button_combination),
    must(zelda_current_situation(Session, Third), combination_situation),
    must(Second \= Third, combination_successor),
    must(
        manual_press_button(Session, [left, b], 75, Fourth),
        explicit_prompt_control
    ),
    must(Third \= Fourth, explicit_control_successor),
    manual_close(Session),
    format("Manual Prolog prompt control test passed.~n", []).

:- initialization(run_manual_prompt_controls).
