# Security

## Report a vulnerability

Use [Report a vulnerability](https://github.com/quietforge-dev123/ai-snake-from-scratch/security/advisories/new) to send a private report. Include the affected commit, operating system, Python version, minimal reproduction steps and expected impact. Remove personal details, credentials and local inspector links from any attachments.

If private reporting is unavailable, open a public issue requesting a private contact channel. Keep the vulnerability details private.

## Running locally

- Use an isolated Python environment and review dependencies before installing them.
- Only pass a trusted directory to `--scope`. The launcher imports and executes its Python module. Keep the inspector on your own machine and close the game when done.
- Work in a separate copy when experimenting with training or data generation. The scripts write files in the project and some execute on import.
