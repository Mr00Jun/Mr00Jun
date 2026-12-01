# GPU 3D 학습기 첫 실행 확인 (필요하면 여기서 한 번 컴파일됨)
import torch
import gsplat

m = torch.randn(100, 3, device="cuda") * 0.1
m[:, 2] += 2
q = torch.nn.functional.normalize(torch.randn(100, 4, device="cuda"), dim=-1)
K = torch.tensor([[[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]]], device="cuda")
r, _, _ = gsplat.rasterization(m, q, torch.full((100, 3), 0.02, device="cuda"), torch.full((100,), 0.5, device="cuda"),
                               torch.rand(100, 3, device="cuda"), torch.eye(4, device="cuda")[None], K, 64, 64)
print("ok", tuple(r.shape))
