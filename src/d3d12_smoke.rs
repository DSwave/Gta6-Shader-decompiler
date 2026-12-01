use super::*;
use std::mem::ManuallyDrop;
use std::time::Instant;
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND, IDXGIFactory1,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

pub(crate) fn run_fixture(adapter: Option<usize>) -> Result<HardwareReport, String> {
    let artifact = compile_fixture(BinaryTarget::Dxil)?;
    // The only executable input is the built-in shader with bounded memory accesses.
    unsafe { dispatch(artifact, adapter) }
}

unsafe fn dispatch(
    artifact: ShaderArtifact,
    adapter: Option<usize>,
) -> Result<HardwareReport, String> {
    unsafe {
        let (adapter_index, adapter, device) = select_device(adapter)?;
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_5,
        };
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&mut sm as *mut D3D12_FEATURE_DATA_SHADER_MODEL).cast(),
                size_of_val(&sm) as u32,
            )
            .map_err(dx_error)?;
        if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_5.0 {
            return Err("D3D12 adapter does not support shader model 6.5".into());
        }

        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .map_err(dx_error)?;
        let frequency = queue.GetTimestampFrequency().map_err(dx_error)?;
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .map_err(dx_error)?;
        let root = root_signature(&device)?;
        let mut pso = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: artifact.binary.as_ptr().cast(),
                BytecodeLength: artifact.binary.len(),
            },
            ..Default::default()
        };
        let pipeline = device.CreateComputePipelineState::<ID3D12PipelineState>(&pso);
        ManuallyDrop::drop(&mut pso.pRootSignature);
        let pipeline = pipeline.map_err(dx_error)?;
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pipeline)
            .map_err(dx_error)?;
        let upload = buffer(
            &device,
            BYTES,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let gpu = buffer(
            &device,
            BYTES,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )?;
        let readback = buffer(
            &device,
            BYTES + 16,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        )?;

        let mut mapped = std::ptr::null_mut();
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        upload
            .Map(0, Some(&empty), Some(&mut mapped))
            .map_err(dx_error)?;
        std::ptr::copy_nonoverlapping(
            fixture_inputs().as_ptr().cast::<u8>(),
            mapped.cast(),
            BYTES as usize,
        );
        upload.Unmap(
            0,
            Some(&D3D12_RANGE {
                Begin: 0,
                End: BYTES as usize,
            }),
        );

        let mut query = None;
        device
            .CreateQueryHeap::<ID3D12QueryHeap>(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: 2,
                    NodeMask: 0,
                },
                &mut query,
            )
            .map_err(dx_error)?;
        let query = query.ok_or("D3D12 returned no query heap")?;
        list.CopyBufferRegion(&gpu, 0, &upload, 0, BYTES);
        transition(
            &list,
            &gpu,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        list.SetComputeRootSignature(&root);
        list.SetComputeRootUnorderedAccessView(0, gpu.GetGPUVirtualAddress());
        list.EndQuery(&query, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        list.Dispatch(2, 1, 1);
        list.EndQuery(&query, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        transition(
            &list,
            &gpu,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        list.CopyBufferRegion(&readback, 0, &gpu, 0, BYTES);
        list.ResolveQueryData(&query, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &readback, BYTES);
        list.Close().map_err(dx_error)?;
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .map_err(dx_error)?;
        let executable: ID3D12CommandList = list.cast().map_err(dx_error)?;
        let event = CreateEventW(None, false, false, None).map_err(dx_error)?;
        if let Err(error) = fence.SetEventOnCompletion(1, event) {
            let _ = CloseHandle(event);
            return Err(dx_error(error));
        }
        let started = Instant::now();
        queue.ExecuteCommandLists(&[Some(executable)]);
        if let Err(error) = queue.Signal(&fence, 1) {
            execution_failed(&device, &dx_error(error));
        }
        let status = WaitForSingleObject(event, 5000);
        let cpu_submit_wait_us = started.elapsed().as_micros();
        let _ = CloseHandle(event);
        if status != WAIT_OBJECT_0 || fence.GetCompletedValue() == u64::MAX {
            let reason = if status == WAIT_TIMEOUT {
                "D3D12 fence timed out"
            } else {
                "D3D12 fence failed"
            };
            execution_failed(&device, reason);
        }

        let range = D3D12_RANGE {
            Begin: 0,
            End: BYTES as usize + 16,
        };
        readback
            .Map(0, Some(&range), Some(&mut mapped))
            .map_err(dx_error)?;
        let mut actual = [0u32; WORDS];
        let mut ticks = [0u64; 2];
        std::ptr::copy_nonoverlapping(
            mapped.cast::<u8>(),
            actual.as_mut_ptr().cast(),
            BYTES as usize,
        );
        std::ptr::copy_nonoverlapping(
            mapped.cast::<u8>().add(BYTES as usize),
            ticks.as_mut_ptr().cast(),
            16,
        );
        readback.Unmap(0, Some(&empty));

        Ok(HardwareReport {
            backend: "d3d12",
            adapter_index,
            adapter,
            artifact_sha256: artifact.sha256,
            artifact_validation: artifact.validation,
            compiler_version: artifact.compiler_version,
            dispatch_groups: [2, 1, 1],
            workgroup_size: [32, 1, 1],
            cpu_submit_wait_us,
            gpu_timestamp_ns: (frequency != 0)
                .then(|| (ticks[1].wrapping_sub(ticks[0]) as f64) * 1e9 / frequency as f64),
            compared_words: WORDS,
            interpreter_status: compare_interpreter(actual)?,
            mismatches: compare(actual),
        })
    }
}

unsafe fn select_device(requested: Option<usize>) -> Result<(usize, String, ID3D12Device), String> {
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().map_err(dx_error)?;
        for index in 0.. {
            let adapter = match factory.EnumAdapters1(index) {
                Ok(adapter) => adapter,
                Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(error) => return Err(dx_error(error)),
            };
            if requested.is_some_and(|id| id != index as usize) {
                continue;
            }
            let desc = adapter.GetDesc1().map_err(dx_error)?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let mut device = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_ok()
                && let Some(device) = device
            {
                let name = String::from_utf16_lossy(
                    desc.Description.split(|&v| v == 0).next().unwrap_or(&[]),
                );
                return Ok((index as usize, name, device));
            }
        }
        Err("no matching physical D3D12 GPU".into())
    }
}

unsafe fn root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature, String> {
    unsafe {
        let parameter = D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR::default(),
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: 1,
            pParameters: &parameter,
            ..Default::default()
        };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
            .map_err(dx_error)?;
        let blob = blob.ok_or("D3D12 returned no serialized root signature")?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes).map_err(dx_error)
    }
}

unsafe fn buffer(
    device: &ID3D12Device,
    bytes: u64,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Result<ID3D12Resource, String> {
    unsafe {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut buffer = None;
        device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut buffer)
            .map_err(dx_error)?;
        buffer.ok_or_else(|| "D3D12 returned no buffer resource".into())
    }
}

unsafe fn transition(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    unsafe {
        let mut barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(resource.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
    }
}

fn dx_error(error: windows::core::Error) -> String {
    format!("D3D12 hardware fixture failed: {error}")
}

fn execution_failed(device: &ID3D12Device, reason: &str) -> ! {
    let removal = unsafe { device.GetDeviceRemovedReason() }.err();
    eprintln!("error: {reason}, device removal: {removal:?}");
    // Exit the one-shot process without releasing objects that may still be in flight.
    std::process::exit(4);
}
