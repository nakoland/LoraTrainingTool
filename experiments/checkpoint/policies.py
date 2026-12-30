"""Worker-local experiments. These hooks are never imported by the training UI."""
import torch


class ActivationCopy:
    """Move large intermediate tensors to pinned host buffers on a transfer stream."""
    def __init__(self):
        self.stream = torch.cuda.Stream()
        self.bytes = 0

    def pack(self, tensor):
        t = tensor.detach()
        if (not t.is_cuda or not t.is_floating_point() or t.ndim < 2
                or t.nbytes < 48 * 2**20 or not t.is_contiguous() or t.shape[0] in (3072, 8192, 16384)):
            return t
        host = torch.empty_like(t, device="cpu", pin_memory=True)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            host.copy_(t, non_blocking=True)
            t.record_stream(self.stream)
            event = self.stream.record_event()
        self.bytes += t.nbytes
        return host, event, t.device

    @staticmethod
    def unpack(saved):
        if isinstance(saved, torch.Tensor):
            return saved
        host, event, device = saved
        torch.cuda.current_stream(device).wait_event(event)
        return host.to(device, non_blocking=True)
