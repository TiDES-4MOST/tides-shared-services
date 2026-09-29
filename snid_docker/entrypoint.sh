#!/bin/bash
set -e

if [[ LOCAL_MODE ]]; then
	chmod 777 /snid_api_runs
fi

# Ensure required directories exist (permissions already correct)
mkdir -p /media/snid_template_options

# Start the service
exec su -s /bin/bash sniduser -c "$*"


