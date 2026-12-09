//! NYXO front end.
//!
//! Pipeline: source loading, lexing, parsing, AST construction, diagnostics.
//! Nothing in this crate executes a program.

pub mod ast;
pub mod diagnostic;
pub mod lexer;
pub mod parser;
pub mod source;
pub mod token;
pub use diagnostic::{Diagnostic, Severity};
pub use parser::ParseOutput;
pub use source::{Dialect, Position, SourceFile, Span};

/// Lex and parse a source file, returning the module and any diagnostics.
pub fn parse(file: &SourceFile) -> ParseOutput {
    parser::parse_file(file)
}
