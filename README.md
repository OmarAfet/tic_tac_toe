# Tic-Tac-Toe 🎮

![Build Status](https://github.com/OmarAfet/tic_tac_toe/actions/workflows/rust.yml/badge.svg) ![Rust](https://img.shields.io/badge/language-Rust-orange)

> *Can you beat an AI that has played 200,000 games against itself?*

Tic-Tac-Toe is an unbeatable command-line Tic-Tac-Toe game built in **100% Rust**. It features a Reinforcement Learning agent trained from scratch using **Q-Learning** (tabular method). No Python, no heavy ML frameworks—just pure Rust logic.

## Installation

### Method A: Pre-built Binary
Download the latest pre-built binary for your operating system from the [Releases](https://github.com/OmarAfet/tic_tac_toe/releases) page.

### Method B: From Source
1. Ensure you have [Rust installed](https://rustup.rs/).
2. Clone the repository:
   ```bash
   git clone https://github.com/OmarAfet/tic_tac_toe.git
   cd tic_tac_toe
   ```
3. Run the game:
   ```bash
   cargo run --release -- play
   ```

## How to Play

The CLI has three modes:

### 1. Play Mode (`play`)
Challenge the AI. You play as **X** (Green), the AI plays as **O** (Red).
```bash
cargo run -- play
```

### 2. Spectator Mode (`watch`)
Watch the AI play against itself in an infinite loop. Great for seeing perfect gameplay.
```bash
cargo run -- watch
```

### 3. Training Mode (`train`)
Retrain the AI from scratch. Runs 200,000 episodes of self-play and saves the `brain.json`.
```bash
cargo run -- train
```

## The Tech Stack
- **Language:** Rust 🦀
- **Algorithm:** Q-Learning (Tabular)
- **Storage:** `brain.json` (Serialized HashMap)
- **CLI:** `clap`
- **Colors:** `colored`

## License
MIT
