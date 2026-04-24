# Cricket - A CLI Coding Agent

A Rust-based CLI coding agent that helps you navigate and modify codebases. Inspired by Mistral Vibe and other AI-assisted development tools.

## Features

- **File Operations**: Read, write, list, and delete files
- **Code Search**: Grep-like pattern searching across files
- **Shell Commands**: Execute bash/shell commands
- **Git Integration**: Run git commands (status, diff, log, commit, add)
- **Natural Language**: Understand and execute natural language requests
- **LLM Integration**: Connect to various LLM providers (Mistral, OpenAI, Anthropic, Ollama)
- **Interactive Mode**: REPL-style interface with command history

## Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/cricket
cd cricket

# Build and install
cargo build --release
cp target/release/cricket /usr/local/bin/cricket
```

Or using cargo:
```bash
cargo install --path .
```

## Quick Start

### List available tools
```bash
cricket --list-tools
```

### Execute a single command
```bash
cricket -c "read_file(path='src/main.rs')"
```

### Natural language commands
```bash
cricket -c "read src/main.rs"
cricket -c "search for TODO in src"
cricket -c "list files in src/"
cricket -c "run git status"
```

### Interactive mode
```bash
cricket
# or
cricket -i
# Type commands or natural language requests
# Type 'help' for available commands
# Type 'exit' to quit
```

## Usage Examples

### File Operations
```bash
# Read a file
cricket -c "read_file(path='src/main.rs', limit=50)"

# List files in a directory
cricket -c "list_files(path='src', recursive=true)"

# Write to a file
cricket -c "write_file(path='test.txt', content='Hello World', overwrite=true)"

# Delete a file
cricket -c "delete_file(path='test.txt')"
```

### Code Search
```bash
# Search for a pattern
cricket -c "grep(pattern='fn main', path='src', case_sensitive=false)"

# Natural language search
cricket -c "search for TODO comments"
cricket -c "find all error handling in src"
```

### Shell Commands
```bash
cricket -c "bash(command='ls -la')"
cricket -c "run cargo build"
```

### Git Operations
```bash
cricket -c "git status"
cricket -c "git_diff()"
cricket -c "git_log(max_count=5, oneline=true)"
```

## Configuration

### Environment Variables

- `LLM_API_KEY`: API key for the LLM provider
- `LLM_API_URL`: Custom API endpoint URL

### Command Line Options

```bash
cricket --help
```

```
USAGE:
    cricket [OPTIONS]

OPTIONS:
    -p, --path <DIRECTORY>          Path to the codebase directory (default: current directory)
    -v, --verbose                   Enable verbose logging
    -i, --interactive               Start in interactive mode (default)
    -c, --command <COMMAND>        Execute a single command and exit
        --list-tools               List available tools and exit
    -a, --api-key <API_KEY>        API key for the LLM provider [env: LLM_API_KEY]
        --api-url <API_URL>        API endpoint URL (overrides default for provider) [env: LLM_API_URL]
        --provider <PROVIDER>      LLM provider to use [default: mistral] [possible values: mistral, 
                                    openai, anthropic, ollama]
        --model <MODEL>            Model to use [default: mistral-tiny]
        --max-tokens <MAX_TOKENS>  Maximum tokens in response [default: 4096]
        --temperature <TEMPERATURE> Temperature for sampling [default: 0.7]
    -h, --help                       Print help information
    -V, --version                    Print version information
```

## Tools Reference

| Tool | Description | Parameters |
|------|-------------|------------|
| `read_file` | Read file content | path, offset, limit |
| `write_file` | Write to a file | path, content, overwrite |
| `list_files` | List directory contents | path, recursive, pattern |
| `delete_file` | Delete a file | path |
| `grep` | Search for patterns | pattern, path, max_matches, recursive, case_sensitive, include, exclude |
| `bash` | Execute shell command | command, timeout, cwd |
| `git` | Execute git command | command, timeout, cwd |
| `git_status` | Show git status | cwd |
| `git_diff` | Show git diff | range, cwd |
| `git_log` | Show git log | max_count, oneline, cwd |
| `git_add` | Stage files | files, all, cwd |
| `git_commit` | Create commit | message, all, amend, cwd |

## Architecture

```
cricket/
├── Cargo.toml
└── src/
    ├── main.rs          # CLI entry point
    ├── config.rs        # Configuration management
    ├── agent.rs         # Agent loop and state
    ├── llm/
    │   ├── mod.rs       # LLM types
    │   └── providers.rs # Provider implementations
    └── tools/
        ├── mod.rs       # Tool trait and registry
        ├── file_tools.rs
        ├── shell_tools.rs
        ├── grep_tools.rs
        └── git_tools.rs
```

## Supported LLM Providers

- **Mistral AI**: Default provider, uses `https://api.mistral.ai/v1/chat/completions`
- **OpenAI**: Uses `https://api.openai.com/v1/chat/completions`
- **Anthropic**: Uses `https://api.anthropic.com/v1/messages`
- **Ollama**: Local provider, uses `http://localhost:11434/api/chat`

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -am 'Add some feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

## License

MIT License
