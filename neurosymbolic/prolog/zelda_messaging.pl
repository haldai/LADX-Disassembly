:- module(zelda_messaging, [
    controller_channel_open/4,
    controller_channel_attached/1,
    controller_channel_send/5,
    controller_channel_claim/2,
    controller_channel_wait/2,
    controller_channel_ack/2,
    controller_channel_release/2,
    controller_channel_status/2,
    controller_channel_close/1,
    supervisor_endpoint_open/3,
    supervisor_endpoint_wait/1,
    supervisor_endpoint_send/4,
    supervisor_endpoint_ack/1,
    supervisor_endpoint_release/1,
    supervisor_controller_alive/0,
    supervisor_endpoint_close/0
]).

/** <module> ScryNeuro bindings for acknowledged controller/supervisor mailboxes.

The Python transport owns atomic files and the child process. This module owns
only ScryNeuro handles. Payloads are JSON character lists so the protocol does
not depend on Python object identity or Prolog term serialization.
*/

:- use_module('../../.vendor/scryneuro/prolog/scryer_py.pl').
:- use_module(library(iso_ext)).

:- dynamic(controller_channel/2).
:- dynamic(supervisor_endpoint/1).

controller_channel_open(Session, Root, Channel, Status) :-
    \+ controller_channel(Session, _),
    text_chars(Root, RootChars),
    text_chars(Channel, ChannelChars),
    py_import("neurosymbolic.messaging", Module),
    with_py(Module, (
        py_getattr(Module, "ControllerChannel", Class),
        with_py(Class, (
            py_from_str(RootChars, RootHandle),
            with_py(RootHandle, (
                py_from_str(ChannelChars, ChannelHandle),
                with_py(
                    ChannelHandle,
                    py_invoke(Class, RootHandle, ChannelHandle, Endpoint)
                )
            ))
        ))
    )),
    assertz(controller_channel(Session, Endpoint)),
    controller_channel_status(Session, Status),
    !.

controller_channel_attached(Session) :-
    controller_channel(Session, _).

controller_channel_send(Session, Kind, Payload, Correlation, Envelope) :-
    controller_channel(Session, Endpoint),
    text_chars(Kind, KindChars),
    text_chars(Payload, PayloadChars),
    text_chars(Correlation, CorrelationChars),
    py_from_str(KindChars, KindHandle),
    with_py(KindHandle, (
        py_from_str(PayloadChars, PayloadHandle),
        with_py(PayloadHandle, (
            py_from_str(CorrelationChars, CorrelationHandle),
            with_py(CorrelationHandle, (
                py_call(
                    Endpoint,
                    "send_json",
                    KindHandle,
                    PayloadHandle,
                    CorrelationHandle,
                    Result
                ),
                with_py(Result, py_to_str(Result, Envelope))
            ))
        ))
    )),
    !.

controller_channel_claim(Session, Messages) :-
    controller_channel(Session, Endpoint),
    py_call(Endpoint, "claim_json", Result),
    with_py(Result, py_to_str(Result, Messages)),
    !.

controller_channel_wait(Session, Messages) :-
    controller_channel(Session, Endpoint),
    py_call(Endpoint, "wait_json", Result),
    with_py(Result, py_to_str(Result, Messages)),
    !.

controller_channel_ack(Session, Receipts) :-
    controller_channel_string_call(Session, "ack_json", Receipts, _),
    !.

controller_channel_release(Session, Receipts) :-
    controller_channel_string_call(Session, "release_json", Receipts, _),
    !.

controller_channel_status(Session, Status) :-
    controller_channel(Session, Endpoint),
    py_call(Endpoint, "status_json", Result),
    with_py(Result, py_to_str(Result, Status)),
    !.

controller_channel_close(Session) :-
    retract(controller_channel(Session, Endpoint)),
    setup_call_cleanup(
        true,
        (
            py_call(Endpoint, "close", Result),
            with_py(Result, py_to_bool(Result, true))
        ),
        py_free(Endpoint)
    ),
    !.

controller_channel_string_call(Session, Method, Value, Integer) :-
    controller_channel(Session, Endpoint),
    text_chars(Value, Chars),
    py_from_str(Chars, Handle),
    with_py(Handle, (
        py_call(Endpoint, Method, Handle, Result),
        with_py(Result, py_to_int(Result, Integer))
    )).

supervisor_endpoint_open(Root, Channel, ControllerPid) :-
    \+ supervisor_endpoint(_),
    text_chars(Root, RootChars),
    text_chars(Channel, ChannelChars),
    py_import("neurosymbolic.messaging", Module),
    with_py(Module, (
        py_getattr(Module, "SupervisorEndpoint", Class),
        with_py(Class, (
            py_from_str(RootChars, RootHandle),
            with_py(RootHandle, (
                py_from_str(ChannelChars, ChannelHandle),
                with_py(ChannelHandle, (
                    py_from_int(ControllerPid, PidHandle),
                    with_py(
                        PidHandle,
                        py_invoken(
                            Class,
                            [RootHandle, ChannelHandle, PidHandle],
                            Endpoint
                        )
                    )
                ))
            ))
        ))
    )),
    assertz(supervisor_endpoint(Endpoint)),
    !.

supervisor_endpoint_wait(Messages) :-
    supervisor_endpoint(Endpoint),
    py_call(Endpoint, "wait_json", Result),
    with_py(Result, py_to_str(Result, Messages)),
    !.

supervisor_endpoint_send(Kind, Payload, Correlation, Envelope) :-
    supervisor_endpoint(Endpoint),
    text_chars(Kind, KindChars),
    text_chars(Payload, PayloadChars),
    text_chars(Correlation, CorrelationChars),
    py_from_str(KindChars, KindHandle),
    with_py(KindHandle, (
        py_from_str(PayloadChars, PayloadHandle),
        with_py(PayloadHandle, (
            py_from_str(CorrelationChars, CorrelationHandle),
            with_py(CorrelationHandle, (
                py_call(
                    Endpoint,
                    "send_json",
                    KindHandle,
                    PayloadHandle,
                    CorrelationHandle,
                    Result
                ),
                with_py(Result, py_to_str(Result, Envelope))
            ))
        ))
    )),
    !.

supervisor_endpoint_ack(Receipts) :-
    supervisor_endpoint_string_call("ack_json", Receipts, _),
    !.

supervisor_endpoint_release(Receipts) :-
    supervisor_endpoint_string_call("release_json", Receipts, _),
    !.

supervisor_controller_alive :-
    supervisor_endpoint(Endpoint),
    py_call(Endpoint, "controller_alive", Result),
    with_py(Result, py_to_bool(Result, true)).

supervisor_endpoint_close :-
    retract(supervisor_endpoint(Endpoint)),
    setup_call_cleanup(
        true,
        (
            py_call(Endpoint, "close", Result),
            with_py(Result, py_to_bool(Result, true))
        ),
        py_free(Endpoint)
    ),
    !.

supervisor_endpoint_string_call(Method, Value, Integer) :-
    supervisor_endpoint(Endpoint),
    text_chars(Value, Chars),
    py_from_str(Chars, Handle),
    with_py(Handle, (
        py_call(Endpoint, Method, Handle, Result),
        with_py(Result, py_to_int(Result, Integer))
    )).

text_chars(Value, Chars) :-
    atom(Value),
    !,
    atom_chars(Value, Chars).
text_chars(Chars, Chars).
