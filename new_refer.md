If the check is inside XGBoost C++ and you cannot modify or rebuild XGBoost, I would investigate **ways to change what the check observes, bypass the specific validation path, or avoid the communication implementation that performs it.**

There are several avenues worth testing. Some are genuine workarounds; others are experiments that may fail but will tell us exactly where the restriction lies.

My priority would be to find a solution that preserves:

- Unmodified XGBoost binary.
- Two or more distributed ranks.
- One physical A100.
- MPS-based concurrent execution.
- Eventually, Green Context-based SM differentiation.

## **1. Options ranked by feasibility**

| Option                            | Idea                                                                          | Assessment                                              |
| --------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------- |
| A. CUDA device ordinal remapping  | Make workers report different logical CUDA devices                            | Worth testing, but physical-device checks may defeat it |
| B. Alternative collective backend | Avoid the NCCL-specific device communicator                                   | Worth investigating                                     |
| C. XGBoost binary/version change  | Find a release with different validation behavior                             | Worth investigating                                     |
| D. NCCL multi-rank GPU support    | Allow multiple NCCL ranks on one physical GPU                                 | Depends on XGBoost's check too                          |
| E. Runtime binary patching        | Alter the validation in the compiled library                                  | Technically possible, fragile and not my first choice   |
| F. CUDA interception              | Intercept device-query calls and manipulate reported identity                 | Experimental and risky                                  |
| G. Separate CUDA contexts         | Investigate whether the validation distinguishes contexts or physical devices | Unlikely to bypass a physical uniqueness check          |

## **2. The most important finding: NCCL now has a relevant feature**

There is a potentially useful development: NVIDIA NCCL 2.30 introduced `NCCL_MULTI_RANK_GPU_ENABLE`.

```
export NCCL_MULTI_RANK_GPU_ENABLE=1
```

It explicitly allows multiple ranks to use the same GPU. NVIDIA documents this as experimental, with a default configuration intended to support up to two ranks per GPU. It also warns about resource exhaustion and hangs.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NCCL 2.32.3 documentation+1



However, this is not an XGBoost bypass.

Your XGBoost validation happens in `NcclDeviceCommunicator` before NCCL can take advantage of this feature.

The distinction is:

```
XGBoost validation
       |
       |  Rejects duplicate GPU assignments
       v
NCCL communicator initialization
       |
       |  NCCL 2.30+ can potentially accept them
       v
Distributed communication
```

So the NCCL feature is useful only if we can get past the XGBoost check.

## **3. The options I would actually try**

### **Option A — CUDA device identity remapping**

First diagnostic experiment

The idea is to establish precisely what XGBoost considers a unique device.

Test these configurations:

| Rank 0                 | Rank 1                   | Expected diagnostic       |
| ---------------------- | ------------------------ | ------------------------- |
| CUDA 0                 | CUDA 0                   | Baseline failure          |
| CUDA 0                 | CUDA 0, separate process | Test MPS                  |
| Separate CUDA contexts | Same physical GPU        | Test identity assumptions |
| Separate MIG instances | Same physical GPU        | Distinct CUDA devices     |

Important: CUDA contexts do not ordinarily create separate CUDA device identities. So separate contexts alone are unlikely to satisfy a check that counts physical or CUDA device identities.

**My expectation:** ordinary device remapping will not solve the problem if XGBoost is comparing physical device identity.

### **Option B — Try a different XGBoost binary/version**

High research priority

Investigate whether the device uniqueness check exists in the exact XGBoost releases available to you.

The approach:

1. Identify your installed XGBoost version.
2. Inspect the corresponding source release.
3. Compare the `NcclDeviceCommunicator` implementation across versions.
4. Identify whether the uniqueness check is unconditional or conditional.
5. Test a prebuilt release with different behavior, if one exists.

Do not assume upgrading or downgrading removes the check. We need source evidence first.

### **Option C — Runtime binary patching**

Experimental workaround

This is the most direct way to bypass the internal validation while retaining the same compiled XGBoost implementation.

You would not edit XGBoost source or rebuild it.

Conceptually:

```
Python process
     |
     v
Load XGBoost shared library
     |
     v
NcclDeviceCommunicator constructor
     |
     v
Device uniqueness validation
     |
     v
Patched validation branch
     |
     v
NCCL initialization
```

Possible techniques:

- Patch the relevant machine-code conditional branch in the loaded shared library.
- Use a controlled binary-patching wrapper.
- Investigate whether the validation's underlying CUDA device-query call can be intercepted.

But there is a serious catch:

**Bypassing the assertion does not make the underlying communication safe.**

If NCCL cannot support the configuration, training may hang or corrupt execution.

I would only test this in an isolated research environment with a backup of the original library, exact binary identification, and a minimal collective test. I would not deploy it in production.

### **Option D — MIG instances**

Potentially cleanest workaround if available

This is worth separating from Green Contexts.

NCCL 2.31 introduced experimental support for using multiple MIG instances in a communicator. Each rank must use a distinct MIG instance.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NCCL 2.32.3 documentation+1



For example:

```
Physical A100
    |
    +---- MIG instance 0 --> Rank 0
    |
    +---- MIG instance 1 --> Rank 1
```

This gives XGBoost distinct CUDA device identities rather than asking it to accept duplicate identities.

The limitation: you are now using hardware-partitioned GPU instances, not two Green Contexts sharing the full GPU.

Also, verify that the available MIG profiles and XGBoost/NCCL versions support the intended configuration.

### **Option E — Intercept CUDA device queries**

This is different from simply setting `CUDA_VISIBLE_DEVICES`.

The idea is to investigate whether the validation obtains device identities through CUDA runtime APIs that can be intercepted.

Potential APIs to inspect:

```
cudaGetDevice()
cudaGetDeviceCount()
cudaDeviceGetUuid()
cudaDeviceGetPCIBusId()
```

If the validation relies on a particular query, an interposition layer might influence its result.

But there is a fundamental problem: if the NCCL communicator later sees two ranks using the same actual GPU, spoofing their identities does not make their underlying device resources independent.

I would treat this as a diagnostic experiment, not a safe solution.

### **Option F — Green Context + NCCL multi-rank support**

Closest to your final research objective

This is particularly interesting because NVIDIA's NCCL 2.30 documentation explicitly mentions GPU partitioning technologies such as CUDA Green Contexts in the context of multiple ranks sharing a GPU.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NCCL 2.30.3 documentation+1



The intended architecture:

```
                Single A100
                     |
             CUDA Green Contexts
                     |
             +-------+-------+
             |               |
          Context A       Context B
             |               |
           Rank 0          Rank 1
             |               |
          XGBoost          XGBoost
             |               |
             +-------+-------+
                     |
              NCCL communicator
              Multi-rank GPU
```

There are two separate gates:

1. Get XGBoost past its device uniqueness assertion.
2. Ensure NCCL can initialize and communicate using the intended contexts.

NCCL's support does not remove XGBoost's validation.

## **4. My proposed execution order**

I would run the following experiments, in this order:

| Priority | Experiment                          | What it establishes                                      |
| -------- | ----------------------------------- | -------------------------------------------------------- |
| 1        | Inspect exact XGBoost validation    | What is being compared                                   |
| 2        | Test XGBoost versions               | Whether a binary-only solution exists                    |
| 3        | Test NCCL 2.30+                     | Whether the communication layer supports the arrangement |
| 4        | Investigate CUDA identity remapping | Whether the validation can be satisfied legitimately     |
| 5        | Investigate binary-level bypass     | Whether unmodified source can be retained                |
| 6        | Test two-rank NCCL independently    | Whether collective communication works                   |
| 7        | Integrate MPS                       | Concurrent worker execution                              |
| 8        | Integrate Green Contexts            | SM resource differentiation                              |

## **5. Commands I want you to run**

First, let's identify the actual environment.

**XGBoost and CUDA:**

```
python - <<'PY'
import xgboost
import torch

print("XGBoost:", xgboost.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("Visible GPUs:", torch.cuda.device_count())

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
PY
```

**GPU and MIG:**

```
nvidia-smi -L

nvidia-smi --query-gpu=name,uuid,driver_version \
  --format=csv
```

**NCCL:**

```
ldconfig -p | grep libnccl
```

**MPS:**

```
ps aux | grep nvidia-cuda-mps

echo $CUDA_VISIBLE_DEVICES
echo $CUDA_MPS_PIPE_DIRECTORY
```

**XGBoost library location:**

```
python - <<'PY'
import xgboost
print(xgboost.__file__)
print(xgboost.core._LIB)
PY
```

We need the actual shared library path because we will inspect the binary and identify the validation implementation.

## **6. What I need from you**

**1. XGBoost version**

2.x

3.x

Custom / Unknown

**2. NCCL version**

2.30 or newer

Below 2.30

Unknown

**3. MIG configuration**

Disabled

Enabled

Can enable for experiments

**4. What modifications are acceptable?**

Different prebuilt XGBoost version is okay

No binary changes either; external libraries and environment changes are okay

Compiled binary patching is acceptable

**5. Exact error**

Multiple processes within communication group running on same CUDA device is not supported

Submit environment details

**My strongest recommendation:** Investigate Option B and Option C first, while independently validating Option F with a standalone NCCL test.

I would not spend time trying different MPS percentages yet. MPS cannot resolve the XGBoost assertion. And I would not assume that spoofing GPU IDs solves the underlying NCCL communication problem.

The key distinction in this research is getting past the validation **without creating an invalid communicator**. That's what will make the eventual Green Context experiment meaningful.
