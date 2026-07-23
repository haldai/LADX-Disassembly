:- use_module('../../neurosymbolic/prolog/zelda_language.pl').
:- use_module('../../neurosymbolic/prolog/zelda_supervisor.pl').

run :-
    import_test_situation(previous, true, enemy),
    import_test_situation(current, false, disabled),
    meta_feature(previous, enemy_count, 1),
    meta_feature(current, enemy_count, 0),
    meta_interpret(
        previous,
        current,
        became_zero(enemy_count),
        pairs(_)
    ),
    supervisor_decision(
        previous,
        current,
        kill_enemies,
        decision(
            kill_enemies,
            open_chest,
            enemies_cleared,
            100,
            1.0,
            builtin_example
        ),
        pairs(_)
    ),
    \+ supervisor_decision(previous, current, explore, _, _),
    format("~s~n", ["Zelda supervisor meta-interpreter test passed."]).

import_test_situation(Situation, Enabled, Category) :-
    atom_chars(Situation, SituationChars),
    atom_chars(Category, CategoryChars),
    Interpretation = pairs([
        string("situation")-string(SituationChars),
        string("domain")-list([]),
        string("atoms")-list([
            pairs([
                string("predicate")-string("sprite"),
                string("arguments")-list([
                    string("sprite_0"),
                    number(0),
                    number(42),
                    boolean(Enabled)
                ]),
                string("truth")-string("true"),
                string("confidence")-number(1.0),
                string("source_path")-string("sprites.slots.slot_00"),
                string("evidence")-string("semantic")
            ]),
            pairs([
                string("predicate")-string("sprite_category"),
                string("arguments")-list([
                    string("sprite_0"),
                    string(CategoryChars)
                ]),
                string("truth")-string("true"),
                string("confidence")-number(1.0),
                string("source_path")-string("sprites.slots.slot_00.category"),
                string("evidence")-string("semantic")
            ])
        ])
    ]),
    import_interpretation(Interpretation, Situation).

:- initialization(run).
