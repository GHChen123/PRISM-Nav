"""Zero-copy TensorRT 10.x execution wrapper backed by PyTorch CUDA tensors."""
import tensorrt as trt
import torch


class PRISMTensorRTRunner:
    def __init__(self, engine_path: str):
        logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.outputs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = tuple(self.engine.get_tensor_shape(name))
                dtype = self.engine.get_tensor_dtype(name)
                tdtype = torch.float16 if dtype == trt.DataType.HALF else torch.float32
                self.outputs[name] = torch.empty(shape, dtype=tdtype, device="cuda")

    def step(self, obs_t, imu, st, v_goal, h_in, gate_prev):
        inputs = {
            "obs_t": obs_t.contiguous().float(),
            "imu": imu.contiguous().float(),
            "st": st.contiguous().float(),
            "v_goal": v_goal.contiguous().float(),
            "h_in": h_in.contiguous().float(),
            "gate_prev": gate_prev.contiguous().float(),
        }
        for name, tensor in inputs.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
        for name, tensor in self.outputs.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return (
            self.outputs["u_net"].clone().float(),
            self.outputs["gate_out"].clone().float(),
            self.outputs["h_out"].clone().float(),
        )
