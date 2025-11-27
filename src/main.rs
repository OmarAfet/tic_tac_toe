//! Tic-Tac-Toe: An unbeatable Tic-Tac-Toe AI trained with Q-Learning.
//!
//! This crate implements a Reinforcement Learning agent in pure Rust.
//! It uses a tabular Q-Learning approach to master the game of Tic-Tac-Toe.

use clap::{Parser, Subcommand};
use colored::*;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::io::{self, Write};
use std::thread;
use std::time::Duration;

const BRAIN_FILE: &str = "brain.json";

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Train the agent using self-play
    Train,
    /// Play against the trained agent
    Play,
    /// Watch AI play against itself
    Watch,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
enum Player {
    X,
    O,
}

impl Player {
    fn opponent(&self) -> Self {
        match self {
            Player::X => Player::O,
            Player::O => Player::X,
        }
    }
}

impl fmt::Display for Player {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Player::X => write!(f, "{}", "X".green().bold()),
            Player::O => write!(f, "{}", "O".red().bold()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum GameState {
    InProgress,
    Win(Player),
    Draw,
}

struct Board {
    cells: [Option<Player>; 9],
}

impl Board {
    fn new() -> Self {
        Board { cells: [None; 9] }
    }

    fn check_winner(&self) -> GameState {
        const WINNING_COMBINATIONS: [[usize; 3]; 8] = [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8], // Rows
            [0, 3, 6],
            [1, 4, 7],
            [2, 5, 8], // Cols
            [0, 4, 8],
            [2, 4, 6], // Diagonals
        ];

        for &combo in &WINNING_COMBINATIONS {
            if let (Some(p1), Some(p2), Some(p3)) = (
                self.cells[combo[0]],
                self.cells[combo[1]],
                self.cells[combo[2]],
            ) {
                if p1 == p2 && p2 == p3 {
                    return GameState::Win(p1);
                }
            }
        }

        if self.cells.iter().all(|cell| cell.is_some()) {
            return GameState::Draw;
        }

        GameState::InProgress
    }

    fn get_available_moves(&self) -> Vec<usize> {
        self.cells
            .iter()
            .enumerate()
            .filter_map(|(i, cell)| if cell.is_none() { Some(i) } else { None })
            .collect()
    }

    fn make_move(&mut self, idx: usize, player: Player) -> Result<(), &'static str> {
        if idx >= 9 || self.cells[idx].is_some() {
            return Err("Invalid move");
        }
        self.cells[idx] = Some(player);
        Ok(())
    }

    // Returns a string key relative to the given 'perspective' player.
    // If perspective is X, X->X, O->O.
    // If perspective is O, X->O, O->X.
    // The Brain ALWAYS thinks it is 'X' (Player A).
    fn to_relative_key(&self, perspective: Player) -> String {
        self.cells
            .iter()
            .map(|c| match c {
                Some(p) => {
                    if *p == perspective {
                        'X' // It's Me -> map to X
                    } else {
                        'O' // It's Opponent -> map to O
                    }
                }
                None => '.',
            })
            .collect()
    }

    // Helper for display that is not used for logic, but we keep for printing.
    // to_key() is no longer strictly needed for logic, but useful for debugging if we want absolute state.
    // We will remove it to force usage of relative keys.
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for i in 0..3 {
            for j in 0..3 {
                let idx = i * 3 + j;
                match self.cells[idx] {
                    Some(p) => write!(f, " {} ", p)?,
                    None => write!(f, " {} ", idx.to_string().dimmed())?,
                }
                if j < 2 {
                    write!(f, "|")?;
                }
            }
            writeln!(f)?;
            if i < 2 {
                writeln!(f, "---+---+---")?;
            }
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Agent {
    // Key: Board State (Always relative: Me=X, Opponent=O), Value: [Q-value for each of the 9 cells]
    brain: HashMap<String, [f32; 9]>,
    alpha: f32,   // Learning rate
    gamma: f32,   // Discount factor
    epsilon: f32, // Exploration rate
}

impl Agent {
    fn new(alpha: f32, gamma: f32, epsilon: f32) -> Self {
        Agent {
            brain: HashMap::new(),
            alpha,
            gamma,
            epsilon,
        }
    }

    fn get_q_values(&self, state_key: &str) -> [f32; 9] {
        *self.brain.get(state_key).unwrap_or(&[0.0; 9])
    }

    // Modified to take Board and Player, handling the relative key generation internally.
    fn get_action(&self, board: &Board, player: Player) -> usize {
        let available_moves = board.get_available_moves();
        if available_moves.is_empty() {
            return 0;
        }

        let mut rng = rand::thread_rng();
        if rng.gen::<f32>() < self.epsilon {
            let idx = rng.gen_range(0..available_moves.len());
            return available_moves[idx];
        }

        // Get relative key: "How does the board look to ME?"
        let state_key = board.to_relative_key(player);
        let q_values = self.get_q_values(&state_key);

        let mut best_move = available_moves[0];
        let mut best_value = -f32::INFINITY;

        for &m in &available_moves {
            if q_values[m] > best_value {
                best_value = q_values[m];
                best_move = m;
            }
        }
        best_move
    }

    fn update(
        &mut self,
        state: String,
        action: usize,
        reward: f32,
        next_state: String,
        game_over: bool,
    ) {
        let max_next_q = if game_over {
            0.0
        } else {
            let next_q_values = self.brain.get(&next_state).unwrap_or(&[0.0; 9]);
            next_q_values.iter().cloned().fold(-f32::INFINITY, f32::max)
        };

        let current_q_values = self.brain.entry(state).or_insert([0.0; 9]);
        let current_q = current_q_values[action];

        let new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q);
        current_q_values[action] = new_q;
    }

    fn save(&self, filename: &str) {
        let json = serde_json::to_string(&self.brain).expect("Failed to serialize brain");
        std::fs::write(filename, json).expect("Failed to write brain file");
        println!("Brain saved to {}", filename);
    }

    fn load(&mut self, filename: &str) {
        if let Ok(content) = std::fs::read_to_string(filename) {
            self.brain = serde_json::from_str(&content).expect("Failed to deserialize brain");
            println!("Brain loaded from {}", filename);
        } else {
            println!("No local brain found, using embedded default.");
            const EMBEDDED_BRAIN: &str = include_str!("../brain.json");
            self.brain =
                serde_json::from_str(EMBEDDED_BRAIN).expect("Failed to deserialize embedded brain");
        }
    }
}

fn train() {
    let mut agent = Agent::new(0.1, 0.9, 0.1);
    let episodes = 200_000;

    println!("Training for {} episodes...", episodes);

    for episode in 1..=episodes {
        let mut board = Board::new();
        let mut current_player = Player::X;

        // Store (Relative State Key, Action)
        let mut state_history: Vec<(String, usize)> = Vec::new();

        loop {
            // 1. Get relative key for history
            let state_key = board.to_relative_key(current_player);

            // 2. Get action (Agent handles relative view internally)
            let action = agent.get_action(&board, current_player);

            state_history.push((state_key.clone(), action));

            // 3. Apply move
            if board.make_move(action, current_player).is_err() {
                agent.update(state_key, action, -100.0, "TERMINAL".to_string(), true);
                break;
            }

            // 4. Check game status
            let status = board.check_winner();

            if status != GameState::InProgress {
                let reward = match status {
                    GameState::Win(_) => 1.0, // I won
                    GameState::Draw => 0.0,
                    _ => 0.0,
                };

                // Update winner (Last mover)
                let (last_state, last_action) = state_history.pop().unwrap();
                agent.update(
                    last_state,
                    last_action,
                    reward,
                    "TERMINAL".to_string(),
                    true,
                );

                // Update loser (Previous mover)
                if let Some((prev_state, prev_action)) = state_history.pop() {
                    let loser_reward = match status {
                        GameState::Win(_) => -1.0, // I lost
                        GameState::Draw => 0.0,
                        _ => 0.0,
                    };
                    agent.update(
                        prev_state,
                        prev_action,
                        loser_reward,
                        "TERMINAL".to_string(),
                        true,
                    );
                }
                break;
            }

            // 5. Intermediate Update (Learning while playing)
            // Update the PREVIOUS player based on the board state NOW.
            if state_history.len() >= 2 {
                // Get previous player's last move info
                let (prev_state, prev_action) = state_history[state_history.len() - 2].clone();

                // What does the board look like to the PREVIOUS player right now?
                // The previous player is the opponent of the current player.
                let next_state_for_prev = board.to_relative_key(current_player.opponent());

                agent.update(prev_state, prev_action, 0.0, next_state_for_prev, false);
            }

            // Switch turn
            current_player = current_player.opponent();
        }

        if episode % 10_000 == 0 {
            print!("\rEpisodes: {}/{}", episode, episodes);
            io::stdout().flush().unwrap();
        }
    }
    println!("\nTraining complete.");
    agent.save(BRAIN_FILE);
}

fn play() {
    let mut agent = Agent::new(0.0, 0.0, 0.0); // Epsilon 0
    agent.load(BRAIN_FILE);

    println!("Welcome! You are {}", "X".green().bold());
    println!("Enter moves as 0-8 (0 is top-left, 8 is bottom-right).");

    loop {
        let mut board = Board::new();
        let mut current_player = Player::X;
        let mut game_over = false;

        println!("\nNew Game!");
        println!("{}", board);

        while !game_over {
            if current_player == Player::X {
                // Human turn
                print!("Your move (0-8): ");
                io::stdout().flush().unwrap();

                let mut input = String::new();
                io::stdin().read_line(&mut input).unwrap();

                match input.trim().parse::<usize>() {
                    Ok(idx) => {
                        if let Err(e) = board.make_move(idx, Player::X) {
                            println!("Error: {}", e);
                            continue;
                        }
                    }
                    Err(_) => {
                        println!("Please enter a number.");
                        continue;
                    }
                }
            } else {
                // AI turn (O)
                println!("AI is thinking...");
                let action = agent.get_action(&board, Player::O);
                board.make_move(action, Player::O).unwrap();
                println!("AI chose: {}", action);
            }

            println!("{}", board);

            match board.check_winner() {
                GameState::Win(p) => {
                    match p {
                        Player::X => println!("You Win!"),
                        Player::O => println!("AI Wins!"),
                    }
                    game_over = true;
                }
                GameState::Draw => {
                    println!("It's a Draw!");
                    game_over = true;
                }
                GameState::InProgress => {
                    current_player = current_player.opponent();
                }
            }
        }

        println!("Play again? (y/n)");
        let mut input = String::new();
        io::stdin().read_line(&mut input).unwrap();
        if input.trim().to_lowercase() != "y" {
            break;
        }
    }
}

fn watch() {
    let mut agent = Agent::new(0.0, 0.0, 0.0);
    agent.load(BRAIN_FILE);

    loop {
        let mut board = Board::new();
        let mut current_player = Player::X;

        loop {
            print!("\x1B[2J\x1B[1;1H");
            println!("Spectator Mode: AI vs AI");
            println!("------------------------");
            println!("{}", board);

            let status = board.check_winner();
            if status != GameState::InProgress {
                match status {
                    GameState::Win(p) => println!("{} Wins!", p),
                    GameState::Draw => println!("It's a Draw!"),
                    _ => {}
                }
                thread::sleep(Duration::from_millis(500));
                break;
            }

            thread::sleep(Duration::from_millis(250));

            // Agent determines best move for 'current_player'
            let action = agent.get_action(&board, current_player);

            if board.make_move(action, current_player).is_err() {
                println!("AI attempted invalid move. Game Over.");
                break;
            }

            current_player = current_player.opponent();
        }
    }
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Train => train(),
        Commands::Play => play(),
        Commands::Watch => watch(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_board_is_empty() {
        let board = Board::new();
        for cell in board.cells.iter() {
            assert!(cell.is_none());
        }
    }

    #[test]
    fn test_initial_state_is_in_progress() {
        let board = Board::new();
        assert_eq!(board.check_winner(), GameState::InProgress);
    }

    #[test]
    fn test_invalid_move_returns_error() {
        let mut board = Board::new();
        // Test index out of bounds
        assert!(board.make_move(9, Player::X).is_err());

        // Test move on occupied square
        assert!(board.make_move(0, Player::X).is_ok());
        assert!(board.make_move(0, Player::O).is_err());
    }
}
