from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'quadruped_onboard'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools', 'numpy', 'PyYAML'],
    zip_safe=True,
    maintainer='Quadruped Team',
    maintainer_email='dev@quadruped.local',
    description='Onboard STM32 telemetry, trial logger, and posture anomaly inference nodes.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'stm32_telemetry_node = quadruped_onboard.stm32_telemetry_node:main',
            'trial_logger_node = quadruped_onboard.trial_logger_node:main',
            'inference_node = quadruped_onboard.inference_node:main',
            'event_marker_cli = quadruped_onboard.event_marker_cli:main',
        ],
    },
)
