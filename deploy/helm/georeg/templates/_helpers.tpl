{{/* georeg's chart helpers (ADR 0016). */}}

{{- define "georeg.labels" -}}
app.kubernetes.io/name: georeg
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end }}

{{- define "georeg.selector" -}}
app.kubernetes.io/name: georeg
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/* An image's full name: (list $ "coordinator"|"worker"). */}}
{{- define "georeg.image" -}}
{{- $root := index . 0 -}}
{{- $name := index $root.Values.image (index . 1) -}}
{{- $tag := $root.Values.image.tag | default $root.Chart.AppVersion -}}
{{- $registry := required "image.registry is required: the registry the site's pipeline pushed georeg's images to" $root.Values.image.registry -}}
{{ printf "%s/%s:%s" (trimSuffix "/" $registry) $name $tag }}
{{- end }}

{{- define "georeg.dbHost" -}}
{{- if .Values.database.cloudnativepg.enabled -}}
{{ .Release.Name }}-db-rw
{{- else -}}
{{ required "database.external.host is required when cloudnativepg is off" .Values.database.external.host }}
{{- end -}}
{{- end }}

{{/* The DSN georeg takes: user@host:port/db. */}}
{{- define "georeg.dsn" -}}
{{- if .Values.database.cloudnativepg.enabled -}}
georeg@{{ include "georeg.dbHost" . }}:5432/georeg
{{- else -}}
{{- with .Values.database.external -}}
{{ .user }}@{{ include "georeg.dbHost" $ }}:{{ .port }}/{{ .name }}
{{- end -}}
{{- end -}}
{{- end }}

{{- define "georeg.dbPasswordSecret" -}}
{{- if .Values.database.cloudnativepg.enabled -}}
{{ .Release.Name }}-db-app
{{- else -}}
{{ required "database.external.passwordSecret is required when cloudnativepg is off" .Values.database.external.passwordSecret }}
{{- end -}}
{{- end }}

{{/* What every georeg pod's spec starts with: the restricted policy's settings (no user
     ID: OpenShift gives one) and no API token. */}}
{{- define "georeg.podCommon" -}}
securityContext:
  runAsNonRoot: true
  seccompProfile:
    type: RuntimeDefault
automountServiceAccountToken: false
{{- with .Values.image.pullSecrets }}
imagePullSecrets:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end }}

{{/* Where a pod may run: (a coordinator's or a pool's settings). */}}
{{- define "georeg.placement" -}}
{{- with .nodeSelector }}
nodeSelector:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .tolerations }}
tolerations:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- with .affinity }}
affinity:
  {{- toYaml . | nindent 2 }}
{{- end }}
{{- end }}

{{/* The address workers reach the coordinators by, through the proxy. */}}
{{- define "georeg.coordinatorUrl" -}}
{{- $host := ternary .Values.route.grpcHost .Values.host (eq .Values.expose "route") -}}
{{ .Values.workers.coordinatorUrl | default (printf "https://%s" $host) }}
{{- end }}

{{- define "georeg.containerSecurity" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
capabilities:
  drop: [ALL]
{{- end }}

{{/* The storage roots' volumes, mounts and --root arguments. */}}
{{- define "georeg.rootVolumes" -}}
{{- range .Values.roots }}
- name: root-{{ .name }}
  persistentVolumeClaim:
    claimName: {{ required (printf "roots %s: claimName is required" .name) .claimName }}
    readOnly: {{ .readOnly | default false }}
{{- end }}
{{- end }}

{{- define "georeg.rootMounts" -}}
{{- range .Values.roots }}
- name: root-{{ .name }}
  mountPath: /mnt/{{ .name }}
  readOnly: {{ .readOnly | default false }}
{{- end }}
{{- end }}

{{- define "georeg.rootArgs" -}}
{{- range .Values.roots }}
- --root
- {{ printf "%s=/mnt/%s" .name .name | quote }}
{{- end }}
{{- end }}

{{/* The writable places of a read-only image: its home and caches, and /tmp. */}}
{{- define "georeg.scratchVolumes" -}}
- name: state
  emptyDir: {}
- name: tmp
  emptyDir: {}
{{- end }}

{{- define "georeg.scratchMounts" -}}
- name: state
  mountPath: /var/lib/georeg/home
  subPath: home
- name: state
  mountPath: /var/lib/georeg/numba
  subPath: numba
- name: tmp
  mountPath: /tmp
{{- end }}

{{/* Checks the coordinator's own /health from inside the pod: the API answers only its
     own address and the proxy, so a kubelet probe from the node would be refused. */}}
{{- define "georeg.healthProbe" -}}
exec:
  command:
    - python
    - -c
    - "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=5)"
timeoutSeconds: 10
{{- end }}

{{- /* "true" when the cluster's Prometheus operator scrapes the coordinators' metrics
     (a ServiceMonitor), else "". */}}
{{- define "georeg.serviceMonitor" -}}
{{- if and .Values.metrics.enabled .Values.metrics.serviceMonitor (.Capabilities.APIVersions.Has "monitoring.coreos.com/v1/ServiceMonitor") }}true{{ end }}
{{- end }}

{{- /* The worker's arguments: the service's, and its install check's (georeg check). */ -}}
{{- define "georeg.workerArgs" }}
{{- $root := index . 0 }}
{{- $pool := index . 1 }}
- --coordinator
- {{ include "georeg.coordinatorUrl" $root | quote }}
- --token-file
- /var/run/georeg/tokens/$(POD_NAME)
- --name
- $(POD_NAME)
- --resource
- {{ $pool }}
{{- if $root.Values.tls.caSecretName }}
- --ca-file
- /var/run/georeg/ca/ca.crt
{{- end }}
{{- if not $root.Values.workers.cacheGB }}
{{- include "georeg.rootArgs" $root | trim | nindent 0 }}
{{- else }}
- --cache
- /var/cache/georeg
- --cache-gb
- {{ $root.Values.workers.cacheGB | quote }}
{{- end }}
{{- end }}
{{- /* The worker's volume mounts, its install check's too. */ -}}
{{- define "georeg.workerMounts" }}
{{- include "georeg.scratchMounts" . | nindent 0 }}
- {name: tokens, mountPath: /var/run/georeg/tokens, readOnly: true}
{{- if .Values.tls.caSecretName }}
- {name: ca, mountPath: /var/run/georeg/ca, readOnly: true}
{{- end }}
{{- if not .Values.workers.cacheGB }}
{{- include "georeg.rootMounts" . | trim | nindent 0 }}
{{- else }}
- {name: cache, mountPath: /var/cache/georeg}
{{- end }}
{{- end }}
