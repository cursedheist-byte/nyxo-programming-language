//! Print CPU / CUDA / OpenCL hardware probes and verify real GPU execution.
//!
//! Run with: `cargo run --offline -p nyx_tensor --example gpu_probe`
//! Nothing here claims GPU availability without running the device self-test.

use nyx_tensor::gpu::{probe_opencl, GpuContext};
use nyx_tensor::probe_cuda;

fn main() {
    let cpu = nyx_tensor::detect_cpu();
    println!(
        "cpu: arch={} logical={} simd={} avx={} avx2={} fma={}",
        cpu.architecture,
        cpu.logical_cpus,
        cpu.simd_backend,
        cpu.features.avx,
        cpu.features.avx2,
        cpu.features.fma
    );

    let cuda = probe_cuda();
    println!(
        "cuda: available={} driver_loaded={} driver_version={:?}",
        cuda.available, cuda.driver_loaded, cuda.driver_version
    );
    println!("cuda.reason: {}", cuda.reason);
    for d in &cuda.devices {
        println!(
            "cuda.device[{}]: name={:?} total_memory_bytes={} compute_capability={:?}",
            d.index, d.name, d.total_memory_bytes, d.compute_capability
        );
    }

    let p = probe_opencl();
    println!("opencl: available={}", p.available);
    println!("opencl.reason: {}", p.reason);
    for pl in &p.platforms {
        println!(
            "opencl.platform[{}]: name={:?} vendor={:?} version={:?} gpu_devices={} cpu_devices={}",
            pl.index, pl.name, pl.vendor, pl.version, pl.devices_gpu, pl.devices_cpu
        );
    }
    println!("opencl.excluded_cpu_devices: {:?}", p.excluded_cpu_devices);
    for d in &p.devices {
        println!(
            "opencl.gpu[{}]: name={:?} platform={:?} vendor={:?} driver={:?} device_version={:?} opencl_c={:?} compute_units={} clock_mhz={} max_work_group={} max_work_item_sizes={:?} address_bits={} global_mem_bytes={} max_alloc_bytes={} local_mem_bytes={}",
            d.index,
            d.name,
            d.platform_name,
            d.vendor,
            d.driver_version,
            d.device_version,
            d.opencl_c_version,
            d.compute_units,
            d.max_clock_mhz,
            d.max_work_group_size,
            d.max_work_item_sizes,
            d.address_bits,
            d.global_memory_bytes,
            d.max_alloc_bytes,
            d.local_memory_bytes
        );
    }

    if !p.available {
        println!("no GPU context opened (explicit reason above); CPU execution only");
        return;
    }
    match GpuContext::open_default() {
        Ok(ctx) => {
            println!(
                "gpu_context: device={:?} program_build_ms={:.3} build_options={:?}",
                ctx.device_info().name,
                ctx.program_build_ms(),
                ctx.build_options()
            );
            match ctx.verify_execution() {
                Ok(st) => println!(
                    "gpu_self_test: passed={} n={} max_abs_error={} sum_out={} expected_sum={} sum_abs_error={} last_kernel_ms={:.4} e2e_ms={:.4}",
                    st.passed,
                    st.n,
                    st.max_abs_error,
                    st.sum_out,
                    st.expected_sum,
                    st.sum_abs_error,
                    st.kernel_ms,
                    st.e2e_ms
                ),
                Err(e) => println!("gpu_self_test: ERROR {}", e),
            }
            println!("gpu_memory_stats: {:?}", ctx.memory_stats());
        }
        Err(e) => println!("gpu_context: ERROR {}", e),
    }
}
