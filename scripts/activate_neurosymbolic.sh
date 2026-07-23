# Source this file from Bash or Zsh to activate the project virtualenv and
# native ScryNeuro library path. Running it as a subprocess cannot modify the
# caller's environment.

if [ -n "${ZSH_VERSION:-}" ]; then
    case "${ZSH_EVAL_CONTEXT:-}" in
        *:file) ;;
        *)
            print -u2 "Source this script: source scripts/activate_neurosymbolic.sh"
            exit 1
            ;;
    esac
    _ZELDA_ACTIVATE_SOURCE="${(%):-%N}"
elif [ -n "${BASH_VERSION:-}" ]; then
    if [ "${BASH_SOURCE[0]}" = "$0" ]; then
        printf '%s\n' \
            "Source this script: source scripts/activate_neurosymbolic.sh" >&2
        exit 1
    fi
    _ZELDA_ACTIVATE_SOURCE="${BASH_SOURCE[0]}"
else
    printf '%s\n' \
        "This activation script supports Bash and Zsh; source it from either shell." >&2
    return 1
fi

if [ "${_ZELDA_NEUROSYMBOLIC_ACTIVE:-0}" = "1" ]; then
    unset _ZELDA_ACTIVATE_SOURCE
    return 0
fi

_ZELDA_ACTIVATE_DIR="$(
    CDPATH= builtin cd -- \
        "$(command dirname -- "$_ZELDA_ACTIVATE_SOURCE")" >/dev/null 2>&1 &&
    command pwd -P
)"
_ZELDA_PROJECT_ROOT="$(command dirname -- "$_ZELDA_ACTIVATE_DIR")"
_ZELDA_VENV_ROOT="$_ZELDA_PROJECT_ROOT/.venv"
_ZELDA_SCRYNEURO_ROOT="$_ZELDA_PROJECT_ROOT/.vendor/scryneuro"

if [ ! -f "$_ZELDA_VENV_ROOT/bin/activate" ]; then
    printf 'Project virtualenv is missing: %s\n' "$_ZELDA_VENV_ROOT" >&2
    unset _ZELDA_ACTIVATE_SOURCE _ZELDA_ACTIVATE_DIR
    unset _ZELDA_PROJECT_ROOT _ZELDA_VENV_ROOT _ZELDA_SCRYNEURO_ROOT
    return 1
fi
if [ ! -d "$_ZELDA_SCRYNEURO_ROOT" ]; then
    printf 'ScryNeuro checkout is missing: %s\n' "$_ZELDA_SCRYNEURO_ROOT" >&2
    unset _ZELDA_ACTIVATE_SOURCE _ZELDA_ACTIVATE_DIR
    unset _ZELDA_PROJECT_ROOT _ZELDA_VENV_ROOT _ZELDA_SCRYNEURO_ROOT
    return 1
fi
if [ -n "${VIRTUAL_ENV:-}" ] && [ "$VIRTUAL_ENV" != "$_ZELDA_VENV_ROOT" ]; then
    printf 'Another virtualenv is active: %s\nDeactivate it before activating %s.\n' \
        "$VIRTUAL_ENV" "$_ZELDA_VENV_ROOT" >&2
    unset _ZELDA_ACTIVATE_SOURCE _ZELDA_ACTIVATE_DIR
    unset _ZELDA_PROJECT_ROOT _ZELDA_VENV_ROOT _ZELDA_SCRYNEURO_ROOT
    return 1
fi

if [ "${SCRYNEURO_HOME+x}" = "x" ]; then
    _ZELDA_OLD_SCRYNEURO_HOME_SET=1
    _ZELDA_OLD_SCRYNEURO_HOME="$SCRYNEURO_HOME"
else
    _ZELDA_OLD_SCRYNEURO_HOME_SET=0
    _ZELDA_OLD_SCRYNEURO_HOME=
fi
if [ "${LD_LIBRARY_PATH+x}" = "x" ]; then
    _ZELDA_OLD_LD_LIBRARY_PATH_SET=1
    _ZELDA_OLD_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
else
    _ZELDA_OLD_LD_LIBRARY_PATH_SET=0
    _ZELDA_OLD_LD_LIBRARY_PATH=
fi

if [ "${VIRTUAL_ENV:-}" != "$_ZELDA_VENV_ROOT" ]; then
    . "$_ZELDA_VENV_ROOT/bin/activate"
fi

_ZELDA_BASE_DEACTIVATE_DEFINITION="$(typeset -f deactivate)"
if [ -z "$_ZELDA_BASE_DEACTIVATE_DEFINITION" ]; then
    printf '%s\n' "The virtualenv did not define deactivate()." >&2
    unset _ZELDA_ACTIVATE_SOURCE _ZELDA_ACTIVATE_DIR
    unset _ZELDA_PROJECT_ROOT _ZELDA_VENV_ROOT _ZELDA_SCRYNEURO_ROOT
    unset _ZELDA_OLD_SCRYNEURO_HOME_SET _ZELDA_OLD_SCRYNEURO_HOME
    unset _ZELDA_OLD_LD_LIBRARY_PATH_SET _ZELDA_OLD_LD_LIBRARY_PATH
    return 1
fi

export SCRYNEURO_HOME="$_ZELDA_SCRYNEURO_ROOT"
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    export LD_LIBRARY_PATH="$SCRYNEURO_HOME:/usr/lib:$LD_LIBRARY_PATH"
else
    export LD_LIBRARY_PATH="$SCRYNEURO_HOME:/usr/lib"
fi
_ZELDA_NEUROSYMBOLIC_ACTIVE=1

deactivate () {
    local _zelda_deactivate_result

    # Restore and invoke the virtualenv's original function before restoring
    # the two native-runtime variables owned by this project wrapper.
    eval "$_ZELDA_BASE_DEACTIVATE_DEFINITION"
    deactivate
    _ZELDA_BASE_DEACTIVATE_STATUS=$?

    if [ "$_ZELDA_OLD_SCRYNEURO_HOME_SET" = "1" ]; then
        export SCRYNEURO_HOME="$_ZELDA_OLD_SCRYNEURO_HOME"
    else
        unset SCRYNEURO_HOME
    fi
    if [ "$_ZELDA_OLD_LD_LIBRARY_PATH_SET" = "1" ]; then
        export LD_LIBRARY_PATH="$_ZELDA_OLD_LD_LIBRARY_PATH"
    else
        unset LD_LIBRARY_PATH
    fi

    unset _ZELDA_ACTIVATE_SOURCE _ZELDA_ACTIVATE_DIR
    unset _ZELDA_PROJECT_ROOT _ZELDA_VENV_ROOT _ZELDA_SCRYNEURO_ROOT
    unset _ZELDA_OLD_SCRYNEURO_HOME_SET _ZELDA_OLD_SCRYNEURO_HOME
    unset _ZELDA_OLD_LD_LIBRARY_PATH_SET _ZELDA_OLD_LD_LIBRARY_PATH
    unset _ZELDA_BASE_DEACTIVATE_DEFINITION
    unset _ZELDA_NEUROSYMBOLIC_ACTIVE

    _zelda_deactivate_result="$_ZELDA_BASE_DEACTIVATE_STATUS"
    unset _ZELDA_BASE_DEACTIVATE_STATUS
    return "$_zelda_deactivate_result"
}

unset _ZELDA_ACTIVATE_SOURCE _ZELDA_ACTIVATE_DIR
