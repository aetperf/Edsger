# AI coding assistants

Two resources help AI coding assistants write correct Edsger code.

## Agent skill

The repository holds an [agent skill](https://github.com/aetperf/Edsger/tree/main/plugins/edsger/skills/edsger), in the open [Agent Skills](https://agentskills.io) format. It tells an agent when to use Edsger, which class fits which problem, and the points that are easy to get wrong: integer vertex identifiers and `permute=True`, directed edges, building the graph once, `run_many` for origin-destination matrices, and the units of the transit assignment. Its examples are run with the tests, so they follow the API.

In Claude Code, install it as a plugin:

```text
/plugin marketplace add aetperf/Edsger
/plugin install edsger@edsger
```

For other agents, copy the `plugins/edsger/skills/edsger` folder of the repository to the skills folder of the agent.

## llms.txt

The documentation is also published as plain text for language models, following the [llms.txt](https://llmstxt.org) convention:

- [llms.txt](https://edsger.readthedocs.io/en/latest/llms.txt): a summary with links to the pages,
- [llms-full.txt](https://edsger.readthedocs.io/en/latest/llms-full.txt): the user guide and the examples in one file.
