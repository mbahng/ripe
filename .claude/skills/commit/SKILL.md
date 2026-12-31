---
name: commit
description: >-
  Commit all uncommitted changes in the ripe repo, routing each change to `main` (the shared supervised-classification template) or to the current model-family branch (diffusion, gan, normalizing-flow, protopnet, prototype, transformer, vae), then rebase every other branch onto the new `main` and push everything to origin. Use when the user asks to commit their changes in ~/ripe, or invokes /commit there.
---

# Commit ripe changes across main and the family branches

`main` is the supervised-classification template: config, dataset, trainer, logger and sweep machinery, plus the MLP, CNN, ResNet, VGG and DenseNet trunks. Every other branch (`diffusion`, `gan`, `normalizing-flow`, `protopnet`, `prototype`, `transformer`, `vae`) is a model family built on top of `main`. This skill builds on the user's global commit skill at `~/.claude/skills/commit/SKILL.md`. Read that first. Everything in it still applies: group by purpose, split files by hunk, write informative messages, never change file contents, and verify at the end. This file adds where each commit goes and what happens to the other branches.

**Push automatically, with no approval step.** Show the plan, then commit, cherry-pick, rebase, and push without waiting. Invoking `/commit` covers the force-pushes of rebased branches too.

**The invariant:** after this skill runs, every family branch has the new `main` as an ancestor. Whenever `main` gets a commit, every other branch is rebased onto it.

## 1. Preflight

```bash
git branch --show-current
git status                     # no rebase, merge, or cherry-pick in progress
git fetch origin               # updates remote-tracking refs only
git worktree list; git stash list
```

- **Current branch** `B`: `main` or a family branch. Any other name, stop and ask.
- **`main`:** if local `main` is behind `origin/main`, fast-forward it (`git merge-base --is-ancestor main origin/main`, then `git branch -f main origin/main`; when `B` is `main`, use `git merge --ff-only origin/main` instead). If they have diverged, stop and ask. Most family branches exist only as remote-tracking branches, so a missing local branch is normal.
- **Rebase targets:** every branch except `main` and `B`, local or remote-only (`git branch -a`). For each, note the counts from `git rev-list --left-right --count origin/main...origin/<b>`: left is how far behind `main` it is, right is how many commits of its own it carries.
- **Record starting shas** of `main`, `B` and every target. They go in the plan, and are the only easy way back (`git branch -f <b> <sha>`).

## 2. Sort each change: main or branch

After grouping by purpose as the global skill describes, tag each group **[main]** or **[B]**. Sort at the hunk level: a shared file can hold both kinds of lines.

**When `B` is `main`,** every group is [main]. The exception is a hunk that only makes sense for one family (for example it references a model that exists only on that branch). Tag it `[?]` and ask in the plan.

**When `B` is a family branch,** decide by this test: *would a supervised-classification run on `main` want this change?*

- **[main]:** improvements to shared machinery that the family branch happened to need. Includes `Config` and its keys, `main.py`, `sweep.py`, the dataset, optimizer and logger code, `src/utils.py`, `src/profiler.py`, the base `Trainer` machinery, the supervised trunks (MLP, CNN, ResNet, VGG, DenseNet) and classification losses, the README sections on those, `.gitignore`, `CLAUDE.md`, `.claude/`, and refactors of a factory that make it easier to extend. A bug fix found while working on a family is [main] when the bug is in code that `main` has.
- **[B]:** everything that defines the family: its `src/model/<family>*.py`, `src/trainer/<family>*.py`, its losses, its configs and sweep specs, its dataset if `main` lacks it, its README section, and the **registration lines** in shared files (a `case` in `init_model`, `init_loss` or `init_trainer`, or the `model.name` dispatch in `Trainer.__new__`), even though the file is shared.
- **`main.py` is always [main] and identical on every branch.** A family branch never edits it. A family that needs a hook gets it from its trainer (`run`, the `Stage` enum with `EVAL`), the logger, or the factories. A `main.py` hunk on a family branch is a mistake: move it to `main` if every branch should have it, otherwise drop it.
- **A family branch's configs are exactly the ones its README teasers run.** Under `setup/cfg/` it keeps `__init__.py` and the configs named by the `--cfg` commands in its README teaser section, and nothing else: the classifier configs and `template.yml` it inherited from `main` are deleted there (not on `main`). A new config on a family branch comes with its teaser (command, gif, table), and a config that no teaser runs is deleted. `prototype` is exempt: it keeps its sweep configs.
- **Files missing from `main`** (check with `git cat-file -e main:<path>`) are [B] by default. If one is genuinely generic, say in the plan that adding it to `main` is a choice and why.
- **Config keys** that a family adds to `Config` are [B]. A key every run now needs is [main].
- **Decide by content, not by path.** A hunk that edits `src/trainer/base.py` to make a base method overridable is [main]. A hunk in the same file that imports `VAETrainer` is [B].
- **Unsure:** tag `[?]` and ask in the plan.

If a [main] group depends on [B] code, it can't go to `main` as it is. Say so in the plan and keep it on [B] rather than splitting it into something that breaks `main`.

## 3. Plan

Show the global skill's plan (full messages, files, hunks, files left out), split into sections:

1. **Commits for `main`**, in order.
2. **Commits for `B`**, in order (none when `B` is `main`).
3. **Rebases onto the new `main`:** `B` first when it is a family branch, then each other branch with its behind/own counts. Warn about branches far behind `main` (`prototype` is over a hundred commits of its own) and about branches that already carry a file `main` is about to add (`prototype` has its own `CLAUDE.md` and `.claude/`). Those will conflict, and `prototype` is also restructured (see "Rebasing `prototype`").
4. **Pushes:** `main` (fast-forward) and a `--force-with-lease` push for every branch that rebases cleanly.
5. **Starting shas** for recovery.

Don't wait for approval: run every step through the push right after showing the plan, unless something below says to stop.

## 4. Execute

Work from the user's checkout. Use temporary worktrees, in the scratchpad, for every other branch, so the user's working tree, including any files left uncommitted, is never switched away.

**a. Smoke test, when [main] changes touch code.** If any [main] group changes `main.py`, `sweep.py`, `src/` or `setup/`, run `python main.py --cfg setup/cfg/mlp_mnist.yml` (about 25 s on GPU) from the checkout while the changes are still uncommitted, and confirm it finishes with the final eval and test. A failing smoke test means `main` would break every branch: stop and report instead of committing. The run writes to `saved/<name>/`, so delete only that directory by its exact path, and never anything else under `saved/` (`saved/fig/` is tracked). Skip this step for docs-only, `CLAUDE.md` and `.claude/` changes.

**b. Commit on `B`.** Run `git reset -q`. Commit all [main] groups first, staging as the global skill describes, and note their shas S1…Sn. Then commit the [B] groups. When `B` is `main`, the [main] groups are the whole job and step c is skipped.

**c. Move the shared commits to main** (family branch only).

```bash
git worktree add <tmp>/main main
git -C <tmp>/main cherry-pick S1 ... Sn
git worktree remove <tmp>/main
```

If a cherry-pick conflicts, run `git -C <tmp>/main cherry-pick --abort`, remove the worktree, and stop. Report which commit failed and ask the user whether to resolve it together or keep that change on `B`. Never resolve conflicts without the user.

**d. Rebase `B` onto main** (family branch only).

```bash
git rebase --autostash main
```

Git drops S1…Sn here because `main` already has them. `--autostash` restores any uncommitted files the user chose to leave out. On conflict, run `git rebase --abort` and stop to report.

**e. Rebase every other branch onto main**, one at a time:

```bash
git branch <b> origin/<b>                # only if no local branch exists yet
git worktree add <tmp>/<b> <b>
git -C <tmp>/<b> rebase main
git worktree remove <tmp>/<b>
```

- If the local `<b>` is strictly behind `origin/<b>`, fast-forward it first (`git branch -f <b> origin/<b>`). If they have diverged, skip that branch and report it.
- On conflict, run `git -C <tmp>/<b> rebase --abort`, remove the worktree, note that the branch failed, and **continue with the remaining branches**. Don't resolve the conflict. The one exception is `prototype`, which follows "Rebasing `prototype`" below.
- Skip the rebase of a branch that already contains `main` (`git merge-base --is-ancestor main <b>`), and don't push it.
- Don't drop or reorder a branch's own commits to make a rebase easier. To drop one commit from the middle of a branch, `git rebase --onto <new> <old-base> <branch>`, never `--onto <new> <the-commit>`.

**f. Push.** First check that each rebased branch has `main` as an ancestor (`git merge-base --is-ancestor main <b>`) and that `git worktree list` shows no temporary worktrees. Then:

```bash
git push origin main
git push --force-with-lease origin B <b1> <b2> ...   # only branches that rebased cleanly
```

- Never force-push `main`. If the plain push of `main` is rejected (someone pushed in the meantime), stop and report instead of forcing it.
- Don't push branches that were skipped or whose rebase failed. Their remote stays as it was.
- If a `--force-with-lease` push is rejected, the remote moved since the fetch. Don't retry with `--force`. Report that branch and keep pushing the others.
- When nothing was added to `main` (only [B] commits), only `B` needs pushing and no other branch is rebased.

## Rebasing `prototype`

`prototype` is the one branch whose Claude material is rewritten, not just replayed. It was built before the repo's `.claude/` layout, so its `CLAUDE.md` is about 1,200 lines of implementation write-ups, measurements and traps. After the rebase it must have the same structure as `main`:

- **`CLAUDE.md`:** lean, like `main`'s: what the branch is, layout, commands, conventions, and the `@.claude/LESSONS.md` import with links to `.claude/README.md` and `.claude/docs/`.
- **`.claude/docs/<topic>.md`:** every implementation detail: forward-pass descriptions, per-family specifics, batch-size and memory measurements, the model registry and results, the multimodal and CAL write-ups, cluster launch recipes. One file per coherent topic (roughly one per top-level `##` section), each listed in `.claude/README.md` with a one-line summary.
- **`.claude/LESSONS.md`:** every gotcha, trap and lesson: "bugs to check for", harness gotchas, `Fixed:` notes that say what to watch for, and anything phrased as a rule (never, always, don't). Group them under topic headings, and keep the header line from `main`'s file.

**Procedure.** Do it in the temporary worktree, after the plain rebase attempt:

1. `git -C <tmp>/prototype rebase main`. If it conflicts only in `CLAUDE.md`, `.claude/README.md` or `.claude/LESSONS.md`, resolve with `git checkout --theirs -- <file>` (the replayed commit's version), `git add`, `git rebase --continue`, and repeat. Any conflict in another path: `git rebase --abort` and report the branch as failed, as for the others.
2. Add **one final commit** that restructures: move text out of `CLAUDE.md` into `docs/` and `LESSONS.md` **verbatim** (only headings may change), merge in `main`'s `CLAUDE.md` skeleton, `.claude/README.md` entries (`commit` skill, docs index) and `LESSONS.md` header, and put `main`'s `.claude/skills/commit/SKILL.md` in place if the branch lacks it. Message subject: `Restructure CLAUDE.md into .claude/docs and LESSONS.md`.
3. **Check nothing was lost:** every non-blank line of the old `CLAUDE.md` (from `git show <before-sha>:CLAUDE.md`, after step 1's merge) appears in exactly one of the new `CLAUDE.md`, `.claude/docs/*.md` or `.claude/LESSONS.md`, apart from headings. If any line is missing, fix it and recheck before pushing. The new `CLAUDE.md` should be under about 100 lines, and has no `## Traps` or `## Gotchas` section.
4. Once `prototype` has this structure, later rebases are plain replays; step 2 only runs again if new implementation write-ups or traps were added to `CLAUDE.md` since.

Report in the summary that `prototype` was restructured, with the line counts before and after and the list of new docs.

## 5. Verify and report

```bash
git status --short                                     # only the files deliberately left out
git log --oneline --graph main B <targets…> -n 40
git merge-base --is-ancestor main <b> && echo ok       # for each rebased branch
git diff --stat main <b> -- main.py                    # empty for every branch
git worktree list                                      # no temporary worktrees left behind
git status -sb                                         # after pushing: B matches origin
```

Report:
- the commits added to `main`, and the commits added to `B`
- which branches were rebased, and which were skipped or failed and why (with the conflicting files)
- the starting shas, for recovery
- which branches were pushed, and any push that was rejected or skipped
- the smoke-test result, or why it was skipped
- the branches left behind `main`, since that breaks the invariant and the user has to resolve them

## Gotchas

- **Rebasing rewrites every family branch's SHAs.** Record the starting SHAs before step 4.
- **Never switch the user's checkout** to `main` or another branch; use worktrees in the scratchpad, and make sure `git worktree list` is clean at the end.
- **`saved/` is untracked except `saved/fig/`.** Run outputs never get committed. The README gifs in `saved/fig/` do, and on `main` they are regenerated from saved frames outside the repo code, so a commit that touches them says why.
- **`prototype` is the branch most likely to fail the rebase, and the only one restructured by it.** It is over a hundred commits of its own and already has a `CLAUDE.md` and `.claude/`, so adding either to `main` is an add/add conflict there. Follow "Rebasing `prototype`"; a conflict in any other path is still reported, never resolved.
- **In a rebase, `--ours` is `main` (the base being rebased onto) and `--theirs` is the branch's own commit.** The reverse of a merge. Only matters if the user asks to resolve a conflict together.
- **A rejected `--force-with-lease` means the remote moved.** Don't retry with `--force`; fetch, look at what changed, and report.
