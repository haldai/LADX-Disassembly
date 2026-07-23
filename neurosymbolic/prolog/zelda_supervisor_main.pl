:- use_module('zelda_supervisor.pl').
:- use_module(library(os)).

main :-
    getenv("ZELDA_MAILBOX_ROOT", Root),
    getenv("ZELDA_MAILBOX_CHANNEL", Channel),
    getenv("ZELDA_CONTROLLER_PID", ControllerPidChars),
    number_chars(ControllerPid, ControllerPidChars),
    format(
        "Starting Zelda supervisor channel ~s for controller ~d.~n",
        [Channel, ControllerPid]
    ),
    supervisor_run(Root, Channel, ControllerPid),
    format("Zelda supervisor stopped.~n", []).

:- initialization(main).
