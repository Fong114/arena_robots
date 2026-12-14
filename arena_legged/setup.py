from setuptools import find_packages, setup

package_name = "arena_legged"

setup(
    name=package_name,
    packages=find_packages(where=".", include=[f"{package_name}*"]),
    package_dir={"": "."},
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "weights.yaml"]),
    ],
    zip_safe=True,
    maintainer="voshch",
    maintainer_email="dev@voshch.dev",
    description="Locomotion sidecar and scan projector for legged robots in Arena.",
    license="BSD-3-Clause",
    entry_points={
        "console_scripts": [
            "policy_runner = arena_legged.policy_runner:main",
            "scan_projector = arena_legged.scan_projector:main",
        ],
    },
)
