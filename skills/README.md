# Task guides

Each folder here is a short guide to one job done with tensomite: the steps in order, a program that works, the limits and where to read more. They are written for people and, in the [Agent Skills](https://agentskills.io) format, for coding agents: the header's `description` says when the guide applies, so an agent loads only the one a task needs.

Guide                                            |For                                                                                       |Example
-------------------------------------------------|------------------------------------------------------------------------------------------|---------------------------------------------------------
[`use-tensomite`](use-tensomite/SKILL.md)        |tensors, broadcasting, gradients, devices, and what to check when something goes wrong    |fits a circle to noisy points by gradient descent
[`train-a-model`](train-a-model/SKILL.md)        |defining a network as modules, training it, saving it, and which attention form to choose |trains a classifier on the CPU in seconds
[`run-a-model`](run-a-model/SKILL.md)            |loading GPT-2 and Llama-family models, generating, streaming, chat, quantising, serving    |continues a prompt with any of them
[`finetune-a-model`](finetune-a-model/SKILL.md)  |fine-tuning GPT-2 with `apps/finetune` and serving the result                             |—

The examples run with `crystal run --release example.cr` from a project that depends on tensomite, and CI type-checks each against the current API.

## Using them with a coding agent

In a project that depends on tensomite, `shards install` puts the guides in `lib/tensomite/skills/`. Link or copy the ones you want to wherever your agent looks for skills, so they follow the shard's version as it updates:

```sh
# Claude Code: a project's skills live in .claude/skills/
mkdir -p .claude/skills
ln -s ../../lib/tensomite/skills/use-tensomite .claude/skills/use-tensomite
ln -s ../../lib/tensomite/skills/train-a-model .claude/skills/train-a-model
```

Other agents that read the Agent Skills format take the same folders in their own skills directory; their documentation names it. For an agent without skills, point its instructions file, such as `AGENTS.md`, at the guide: "To train a model with tensomite, follow `lib/tensomite/skills/train-a-model/SKILL.md`."

Paths in the guides are relative to the tensomite checkout; in a dependent project, prefix them with `lib/tensomite/`.
