fn main() -> anyhow::Result<()> {
    cosmol_rs::screening::run(std::env::args().skip(1))
}
