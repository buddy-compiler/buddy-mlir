# The integration tests need the compiled package and the real checkpoint.
config.excludes = list(config.excludes) + [
    "validate_accuracy.py",
    "validate_synthesis.cpp",
    "validate_server.py",
    "validate_server_abi.cpp",
]
