package com.secs.se363.dto;

import com.fasterxml.jackson.annotation.JsonAnySetter;
import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import java.util.ArrayList;
import java.util.List;

public class PredictionContractDtos {

    public static class PredictionEventRequest {
        @NotBlank
        @JsonProperty("schema_version")
        private String schemaVersion;

        @NotBlank
        @JsonProperty("event_id")
        private String eventId;

        @NotBlank
        @JsonProperty("source_event_id")
        private String sourceEventId;

        @NotBlank
        @JsonProperty("post_id")
        private String postId;

        @NotBlank
        @JsonProperty("replay_run_id")
        private String replayRunId;

        @NotBlank
        @JsonProperty("inference_status")
        private String inferenceStatus;

        @JsonProperty("model_version")
        private String modelVersion;

        @NotBlank
        @JsonProperty("processed_at")
        private String processedAt;

        @JsonProperty("processing_time_ms")
        private Double processingTimeMs;

        @Valid
        @JsonProperty("error")
        private ProcessingErrorDto error;

        @NotNull
        @Valid
        @JsonProperty("checks")
        private List<CheckDto> checks = new ArrayList<>();

        private final List<String> unknownFields = new ArrayList<>();

        @JsonAnySetter
        public void captureUnknown(String key, Object value) {
            this.unknownFields.add(key);
        }

        public String getSchemaVersion() { return schemaVersion; }
        public void setSchemaVersion(String schemaVersion) { this.schemaVersion = schemaVersion; }
        public String getEventId() { return eventId; }
        public void setEventId(String eventId) { this.eventId = eventId; }
        public String getSourceEventId() { return sourceEventId; }
        public void setSourceEventId(String sourceEventId) { this.sourceEventId = sourceEventId; }
        public String getPostId() { return postId; }
        public void setPostId(String postId) { this.postId = postId; }
        public String getReplayRunId() { return replayRunId; }
        public void setReplayRunId(String replayRunId) { this.replayRunId = replayRunId; }
        public String getInferenceStatus() { return inferenceStatus; }
        public void setInferenceStatus(String inferenceStatus) { this.inferenceStatus = inferenceStatus; }
        public String getModelVersion() { return modelVersion; }
        public void setModelVersion(String modelVersion) { this.modelVersion = modelVersion; }
        public String getProcessedAt() { return processedAt; }
        public void setProcessedAt(String processedAt) { this.processedAt = processedAt; }
        public Double getProcessingTimeMs() { return processingTimeMs; }
        public void setProcessingTimeMs(Double processingTimeMs) { this.processingTimeMs = processingTimeMs; }
        public ProcessingErrorDto getError() { return error; }
        public void setError(ProcessingErrorDto error) { this.error = error; }
        public List<CheckDto> getChecks() { return checks; }
        public void setChecks(List<CheckDto> checks) { this.checks = checks; }
        public List<String> getUnknownFields() { return unknownFields; }
    }

    public static class ProcessingErrorDto {
        @NotBlank
        @JsonProperty("code")
        private String code;

        @NotBlank
        @JsonProperty("message")
        private String message;

        private final List<String> unknownFields = new ArrayList<>();

        @JsonAnySetter
        public void captureUnknown(String key, Object value) {
            this.unknownFields.add(key);
        }

        public String getCode() { return code; }
        public void setCode(String code) { this.code = code; }
        public String getMessage() { return message; }
        public void setMessage(String message) { this.message = message; }
        public List<String> getUnknownFields() { return unknownFields; }
    }

    public static class CheckDto {
        @NotBlank
        @JsonProperty("type")
        private String type;

        @NotBlank
        @JsonProperty("status")
        private String status;

        @JsonProperty("confidence")
        private Double confidence;

        @NotNull
        @Valid
        @JsonProperty("evidence")
        private List<EvidenceDto> evidence = new ArrayList<>();

        @JsonProperty("reason")
        private String reason;

        private final List<String> unknownFields = new ArrayList<>();

        @JsonAnySetter
        public void captureUnknown(String key, Object value) {
            this.unknownFields.add(key);
        }

        public String getType() { return type; }
        public void setType(String type) { this.type = type; }
        public String getStatus() { return status; }
        public void setStatus(String status) { this.status = status; }
        public Double getConfidence() { return confidence; }
        public void setConfidence(Double confidence) { this.confidence = confidence; }
        public List<EvidenceDto> getEvidence() { return evidence; }
        public void setEvidence(List<EvidenceDto> evidence) { this.evidence = evidence; }
        public String getReason() { return reason; }
        public void setReason(String reason) { this.reason = reason; }
        public List<String> getUnknownFields() { return unknownFields; }
    }

    public static class EvidenceDto {
        @JsonProperty("claim_id")
        private String claimId;

        @JsonProperty("label")
        private String label;

        @JsonProperty("reason")
        private String reason;

        @NotBlank
        @JsonProperty("source")
        private String source;

        @NotBlank
        @JsonProperty("text")
        private String text;

        @JsonProperty("reference_url")
        private String referenceUrl;

        @JsonProperty("field_name")
        private String fieldName;

        @JsonProperty("regulation_reference")
        private String regulationReference;

        private final List<String> unknownFields = new ArrayList<>();

        @JsonAnySetter
        public void captureUnknown(String key, Object value) {
            this.unknownFields.add(key);
        }

        public String getClaimId() { return claimId; }
        public void setClaimId(String claimId) { this.claimId = claimId; }
        public String getLabel() { return label; }
        public void setLabel(String label) { this.label = label; }
        public String getReason() { return reason; }
        public void setReason(String reason) { this.reason = reason; }
        public String getSource() { return source; }
        public void setSource(String source) { this.source = source; }
        public String getText() { return text; }
        public void setText(String text) { this.text = text; }
        public String getReferenceUrl() { return referenceUrl; }
        public void setReferenceUrl(String referenceUrl) { this.referenceUrl = referenceUrl; }
        public String getFieldName() { return fieldName; }
        public void setFieldName(String fieldName) { this.fieldName = fieldName; }
        public String getRegulationReference() { return regulationReference; }
        public void setRegulationReference(String regulationReference) { this.regulationReference = regulationReference; }
        public List<String> getUnknownFields() { return unknownFields; }
    }
}
