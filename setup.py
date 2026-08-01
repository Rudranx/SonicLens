from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='custom_fused_ops',
    ext_modules=[
        CUDAExtension('custom_fused_ops', [
            'fused_ops.cu',
        ])
    ],
    cmdclass={
        'build_ext':BuildExtension
    }
)