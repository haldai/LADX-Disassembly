:- use_module('../../.vendor/scryneuro/prolog/scryer_py.pl').
:- use_module('zelda_language.pl').
:- use_module('zelda_schema_primitives.pl').

:- initialization((
    py_init,
    py_import("neurosymbolic.bridge", Module),
    py_free(Module),
    py_handle_count(0),
    py_finalize,
    format("~s", ["ScryNeuro Zelda compatibility probe passed."]),
    nl
)).
