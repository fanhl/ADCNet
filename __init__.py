"""Native-resolution crack segmentation with Adaptive Difference and Connectivity Network."""

ARCHITECTURE = "adcnet_v1"
LEGACY_ARCHITECTURES = ("gcdnet_native_connectivity_v1",)
SUPPORTED_ARCHITECTURES = (ARCHITECTURE, *LEGACY_ARCHITECTURES)
