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
{{- if $root.Values.image.registry -}}
{{ printf "%s/%s:%s" (trimSuffix "/" $root.Values.image.registry) $name $tag }}
{{- else -}}
{{ printf "%s:%s" $name $tag }}
{{- end -}}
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

{{/* Restricted-policy settings: no user ID (OpenShift gives one), nothing extra. */}}
{{- define "georeg.podSecurity" -}}
runAsNonRoot: true
seccompProfile:
  type: RuntimeDefault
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
