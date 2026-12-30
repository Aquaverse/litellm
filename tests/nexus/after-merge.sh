#!/bin/sh
set -eu

[ "$(git symbolic-ref --quiet --short HEAD)" = feat/nexus ] || exit 0
case "${0##*/}" in
    post-merge)
        [ "$1" = 0 ] || exit 0
        before=ORIG_HEAD
        ;;
    post-commit)
        git rev-parse --quiet --verify HEAD^2 >/dev/null || exit 0
        before=HEAD^1
        ;;
    *) exit 0 ;;
esac

for remote in $(git remote); do
    url=$(git remote get-url "$remote")
    case "${url%.git}" in
        git@github.com:BerriAI/litellm|https://github.com/BerriAI/litellm|ssh://git@github.com/BerriAI/litellm) ;;
        *) continue ;;
    esac
    main="refs/remotes/$remote/main"
    git rev-parse --quiet --verify "$main" >/dev/null || continue
    git merge-base --is-ancestor "$main" HEAD || continue
    git merge-base --is-ancestor "$main" "$before" && continue

    echo "Checking the Nexus enterprise baseline after merging $remote/main into feat/nexus."
    set -- all
    if [ -n "${NEXUS_MERGE_REPORTS:-}" ]; then
        set -- all --compare "$NEXUS_MERGE_REPORTS/before" --out "$NEXUS_MERGE_REPORTS/after"
    fi
    if ! .venv/bin/python tests/nexus/run.py "$@"; then
        echo "Nexus regression failed or was incomplete. The merge remains local. Check the reports before pushing." >&2
        exit 1
    fi
    exit 0
done
