:- use_module('../../neurosymbolic/prolog/zelda_language.pl').
:- use_module('../../neurosymbolic/prolog/zelda_schema_primitives.pl').

run :-
    Interpretation = pairs([
        string("situation")-string("situation_test"),
        string("domain")-list([
            pairs([
                string("name")-string("link"),
                string("sort")-string("agent"),
                string("source_path")-string("sprites.player")
            ])
        ]),
        string("atoms")-list([
            pairs([
                string("predicate")-string("player_health"),
                string("arguments")-list([
                    string("link"),
                    number(12),
                    number(20)
                ]),
                string("truth")-string("true"),
                string("confidence")-number(1.0),
                string("source_path")-string("sprites.player.health"),
                string("evidence")-string("semantic")
            ]),
            pairs([
                string("predicate")-string("schema_value"),
                string("arguments")-list([
                    string("effects.magic_cost_modifier"),
                    string("unknown")
                ]),
                string("truth")-string("unknown"),
                string("confidence")-number(0.0),
                string("source_path")-string("effects.magic_cost_modifier"),
                string("evidence")-string("semantic")
            ])
        ])
    ]),
    import_interpretation(Interpretation, situation_test),
    domain_term(situation_test, agent, link, 'sprites.player'),
    holds(situation_test, player_health, [link, 12, 20]),
    atom_truth(
        situation_test,
        schema_value,
        ['effects.magic_cost_modifier', unknown],
        unknown,
        0.0
    ),
    schema_value(
        situation_test,
        'effects.magic_cost_modifier',
        unknown
    ),
    \+ holds(
        situation_test,
        schema_value,
        ['effects.magic_cost_modifier', unknown]
    ),
    forget_situation(situation_test),
    \+ domain_term(situation_test, _, _, _),
    format("~s~n", ["Prolog Zelda language test passed."]).

:- initialization(run).
