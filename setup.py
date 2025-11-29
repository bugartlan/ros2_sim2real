from glob import glob

from setuptools import find_packages, setup

package_name = "rl"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/policy", glob("policy/*.pt")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="yl43338-admin",
    maintainer_email="yl43338@my.utexas.edu",
    description="RL policy evaluation",
    license="Apache-2.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": ["reach = rl.reach:main", "peg = rl.peg:main"],
    },
)
