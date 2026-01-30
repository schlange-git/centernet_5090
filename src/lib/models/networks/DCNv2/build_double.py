import os
import sys
import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

this_file = os.path.dirname(os.path.realpath(__file__))
print(this_file)

sources = ['src/dcn_v2_double.c']
headers = ['src/dcn_v2_double.h']
defines = []
extra_objects = []

if torch.cuda.is_available():
    print('Including CUDA code.')
    sources += ['src/dcn_v2_cuda_double.c']
    headers += ['src/dcn_v2_cuda_double.h']
    defines += [('WITH_CUDA', None)]
    extra_objects += ['src/cuda/dcn_v2_im2col_cuda_double.cu.o']
    extra_objects += ['src/cuda/dcn_v2_psroi_pooling_cuda_double.cu.o']
else:
    raise ValueError('CUDA is not available')

sources = [os.path.join(this_file, fname) for fname in sources]
headers = [os.path.join(this_file, fname) for fname in headers]
extra_objects = [os.path.join(this_file, fname) for fname in extra_objects]

extra_compile_args = ['-fopenmp', '-std=c99']

if __name__ == '__main__':
    if len(sys.argv) == 1:
        sys.argv.append('build_ext')
        sys.argv.append('--inplace')
    setup(
        name='dcn_v2_double',
        ext_modules=[
            CUDAExtension(
                name='_ext.dcn_v2_double',
                sources=sources,
                include_dirs=[this_file],
                define_macros=defines,
                extra_objects=extra_objects,
                extra_compile_args={'cxx': extra_compile_args}
            )
        ],
        cmdclass={'build_ext': BuildExtension},
        zip_safe=False,
    )
