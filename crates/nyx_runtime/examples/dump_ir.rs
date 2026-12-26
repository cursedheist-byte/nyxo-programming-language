use nyx_frontend::source::SourceFile;
use nyx_frontend::Dialect;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: dump_ir <file.nyx>");
    let text = std::fs::read_to_string(path).expect("read");
    let file = SourceFile::new(path.clone(), text, Dialect::Nyxo);
    let parsed = nyx_frontend::parse(&file);
    if !parsed.diagnostics.is_empty() {
        eprintln!("parse diagnostics: {}", parsed.diagnostics.len());
        for d in &parsed.diagnostics {
            eprintln!("{:?}", d);
        }
        std::process::exit(1);
    }
    match nyx_runtime::native::lower_and_optimize(&file, &parsed.module) {
        Ok(ir) => print!("{}", nyx_runtime::native::dump_ir(&ir)),
        Err(e) => {
            eprintln!("ERROR:\n{}", e);
            std::process::exit(1);
        }
    }
    let _ = Path::new(".");
}
