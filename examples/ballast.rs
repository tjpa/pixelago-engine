//! Takes GPU memory until `<free MB>` is left free, and holds it until killed (or for `<seconds>`): to run the engine
//! on a large card as on a smaller one. Usage: ballast <free MB> [seconds]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let want: usize = a[1].parse().unwrap();
    let secs: u64 = a.get(2).map_or(3600, |s| s.parse().unwrap());
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    ctx.bind_to_thread().unwrap();
    let (free, _) = cudarc::driver::result::mem_get_info().unwrap();
    let take = (free >> 20).saturating_sub(want);
    let p = unsafe { cudarc::driver::result::malloc_sync(take << 20) }.unwrap();
    let (left, _) = cudarc::driver::result::mem_get_info().unwrap();
    println!("ballast: took {take} MB, {} MB free", left >> 20);
    std::thread::sleep(std::time::Duration::from_secs(secs));
    let _ = p;
}
