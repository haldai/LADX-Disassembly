:- use_module('../../examples/neurosymbolic_predicate_template.pl').

run_neurosymbolic_predicate_template :-
    TrueJson = "{\"situation\":\"situation_test\",\"atom\":{\"predicate\":\"example_enemy_nearby\",\"arguments\":[\"sprite_03\"],\"truth\":\"true\",\"confidence\":0.91,\"source_path\":\"model.example_enemy_nearby\",\"evidence\":\"learned:enemy-nearby-v1\"}}",
    import_example_enemy_nearby_json(TrueJson),
    example_enemy_nearby(
        situation_test,
        sprite_03,
        true,
        0.91,
        'model.example_enemy_nearby',
        'learned:enemy-nearby-v1'
    ),
    trusted_enemy_nearby(situation_test, sprite_03, 0.9),
    \+ trusted_enemy_nearby(situation_test, sprite_03, 0.95),
    FalseJson = "{\"situation\":\"situation_test\",\"atom\":{\"predicate\":\"example_enemy_nearby\",\"arguments\":[\"sprite_03\"],\"truth\":\"false\",\"confidence\":0.93,\"source_path\":\"model.example_enemy_nearby\",\"evidence\":\"learned:enemy-nearby-v2\"}}",
    import_example_enemy_nearby_json(FalseJson),
    \+ trusted_enemy_nearby(situation_test, sprite_03, 0.5),
    example_enemy_nearby(
        situation_test,
        sprite_03,
        false,
        0.93,
        'model.example_enemy_nearby',
        'learned:enemy-nearby-v2'
    ),
    forget_example_predictions(situation_test),
    \+ example_enemy_nearby(situation_test, _, _, _, _, _),
    format("Neuro-symbolic predicate template test passed.~n", []).

:- initialization(run_neurosymbolic_predicate_template).
