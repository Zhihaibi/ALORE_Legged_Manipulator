# NMPC solver generation

The NMPC build uses the seven checked-in ACADO source and header files in
`quadrotor_mpc_codegen/`. Rebuild them only after changing the model.

With ACADO installed and its environment sourced, run these commands from
this directory. The generator writes to its working directory.

```sh
cmake -S . -B build
cmake --build build --target UAV_CAR_model_codegen
(cd build && ./UAV_CAR_model_codegen)
diff -ru quadrotor_mpc_codegen build/quadrotor_mpc_codegen
```

Review any changes before replacing the checked-in files.
