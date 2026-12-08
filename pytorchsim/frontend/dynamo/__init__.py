"""What npu registers in TorchDynamo's registries: device_interface.py, npu's DeviceInterface."""


def install():
    """Register npu's DeviceInterface."""
    from pytorchsim.frontend.dynamo import device_interface

    device_interface.install()
