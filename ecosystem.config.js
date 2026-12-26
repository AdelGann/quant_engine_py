module.exports = {
  apps: [
    {
      name: "meridian-quant",
      script: "scripts/run_api.py",
      cwd: __dirname,
      interpreter: __dirname + "/.venv/bin/python",
      env: { API_PORT: "8001" },
      max_memory_restart: "500M",
    },
  ],
};
