package com.secs.se363;

import static org.hamcrest.Matchers.greaterThanOrEqualTo;
import static org.hamcrest.Matchers.hasSize;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.put;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.context.WebApplicationContext;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.ObjectMapper;

@SpringBootTest
@ActiveProfiles("test")
@Transactional
class PredictionHitlIntegrationTest {

    @Autowired
    private WebApplicationContext wac;

    @Autowired
    private ObjectMapper objectMapper;

    private MockMvc mockMvc;

    @BeforeEach
    void setup() {
        this.mockMvc = MockMvcBuilders.webAppContextSetup(this.wac).build();
    }

    private String readContractExample(String filename) throws Exception {
        Path p = Path.of("..", "contracts", "examples", "prediction", filename);
        if (!Files.exists(p)) {
            p = Path.of("contracts", "examples", "prediction", filename);
        }
        return Files.readString(p, StandardCharsets.UTF_8);
    }

    @Test
    void ingestsAllFiveContractExamplesIdempotentlyAndFiltersHitlQueue() throws Exception {
        String successJson = readContractExample("prediction-success.json");
        String indetJson = readContractExample("prediction-indeterminate.json");
        String noFlagsJson = readContractExample("prediction-no-flags.json");
        String partialJson = readContractExample("prediction-partial.json");
        String failedJson = readContractExample("prediction-failed.json");

        // 1. Ingest all 5 contract examples
        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(successJson))
            .andExpect(status().isCreated())
            .andExpect(jsonPath("$.event_id").value("prediction-0001"))
            .andExpect(jsonPath("$.overall_triage_status").value("FLAGGED"))
            .andExpect(jsonPath("$.review_state").value("PENDING_REVIEW"))
            .andExpect(jsonPath("$.checks", hasSize(3)));

        // Re-ingest same event_id -> idempotent 200 OK
        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(successJson))
            .andExpect(status().isOk())
            .andExpect(jsonPath("$.event_id").value("prediction-0001"));

        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(indetJson))
            .andExpect(status().isCreated())
            .andExpect(jsonPath("$.overall_triage_status").value("INDETERMINATE"))
            .andExpect(jsonPath("$.review_state").value("PENDING_REVIEW"));

        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(noFlagsJson))
            .andExpect(status().isCreated())
            .andExpect(jsonPath("$.overall_triage_status").value("NOT_FLAGGED"))
            .andExpect(jsonPath("$.review_state").value("AUTO_CLEARED"));

        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(partialJson))
            .andExpect(status().isCreated())
            .andExpect(jsonPath("$.overall_triage_status").value("ERROR"));

        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(failedJson))
            .andExpect(status().isCreated())
            .andExpect(jsonPath("$.overall_triage_status").value("ERROR"));

        // 2. HITL queue filter returns FLAGGED + INDETERMINATE (2 events)
        mockMvc.perform(get("/api/v1/predictions").param("queue_only", "true"))
            .andExpect(status().isOk())
            .andExpect(jsonPath("$.content", hasSize(2)));

        // 3. Submit review -> review_state transitions to REVIEWED + Audit log created
        String reviewBody = """
            {
              "claim_id": "C1",
              "decision_label": "PROHIBITED_MEDICAL_CLAIM",
              "regulation_reference": "Nghi dinh 15/2018/ND-CP Dieu 27",
              "reviewer_note": "Xac nhan TPBVSK quang cao chua khoi tieu duong.",
              "reviewer_id": "Nghia"
            }
            """;
        MvcResult revRes = mockMvc.perform(
            post("/api/v1/predictions/prediction-0001/reviews")
                .contentType(MediaType.APPLICATION_JSON)
                .content(reviewBody)
        )
            .andExpect(status().isCreated())
            .andExpect(jsonPath("$.decision_label").value("PROHIBITED_MEDICAL_CLAIM"))
            .andExpect(jsonPath("$.reviewer_id").value("Nghia"))
            .andReturn();

        JsonNode revNode = objectMapper.readTree(revRes.getResponse().getContentAsString());
        long reviewId = revNode.get("id").asLong();

        mockMvc.perform(get("/api/v1/predictions/prediction-0001"))
            .andExpect(status().isOk())
            .andExpect(jsonPath("$.review_state").value("REVIEWED"))
            .andExpect(jsonPath("$.reviews", hasSize(1)));

        // 4. Update review -> UPDATE_REVIEW audit log captures before & after state
        String updateBody = """
            {
              "claim_id": "C1",
              "decision_label": "EXAGGERATED_ABSOLUTE_CLAIM",
              "regulation_reference": "Luat QC 2012 Dieu 8 Khoan 9",
              "reviewer_note": "Cap nhat lai nhan uu tien phong dai.",
              "reviewer_id": "Nghia"
            }
            """;
        mockMvc.perform(put("/api/v1/reviews/" + reviewId).contentType(MediaType.APPLICATION_JSON).content(updateBody))
            .andExpect(status().isOk())
            .andExpect(jsonPath("$.decision_label").value("EXAGGERATED_ABSOLUTE_CLAIM"));

        mockMvc.perform(get("/api/v1/audit-logs"))
            .andExpect(status().isOk())
            .andExpect(jsonPath("$", hasSize(greaterThanOrEqualTo(7))));

        mockMvc.perform(get("/api/v1/stats"))
            .andExpect(status().isOk())
            .andExpect(jsonPath("$.total_events").value(5))
            .andExpect(jsonPath("$.hitl_queue_count").value(2))
            .andExpect(jsonPath("$.reviewed_count").value(1));

        // 5. Delete failed event cleanly
        mockMvc.perform(delete("/api/v1/predictions/prediction-0005").header("X-Actor", "Nghia"))
            .andExpect(status().isNoContent());

        mockMvc.perform(get("/api/v1/predictions/prediction-0005"))
            .andExpect(status().isNotFound());
    }

    @Test
    void postStaysInReviewUntilEveryClaimIsReviewed() throws Exception {
        String event = """
            {
              "schema_version": "0.1.0", "event_id": "claims-001", "source_event_id": "evt-1", "post_id": "post-1",
              "replay_run_id": "run-1", "inference_status": "SUCCESS", "processed_at": "2026-12-18T10:00:00Z",
              "checks": [
                { "type": "metadata_mismatch", "status": "NOT_FLAGGED", "evidence": [] },
                { "type": "exaggerated_claim", "status": "NOT_FLAGGED", "evidence": [] },
                { "type": "prohibited_claim", "status": "FLAGGED", "evidence": [
                  { "source": "post_text", "text": "Chua khoi", "claim_id": "C1", "label": "PROHIBITED_MEDICAL_CLAIM", "reason": "r" },
                  { "source": "post_text", "text": "Vi cam", "claim_id": "C2", "label": "COMPLIANT" } ] }
              ]
            }
            """;
        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON)
                .content(event.replace("\"COMPLIANT\"", "\"OK\"")))
            .andExpect(status().isBadRequest());
        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(event))
            .andExpect(status().isCreated())
            .andExpect(jsonPath("$.checks[2].evidence[0].claim_id").value("C1"))
            .andExpect(jsonPath("$.checks[2].evidence[1].label").value("COMPLIANT"));

        String[][] steps = { { "C1", "IN_REVIEW" }, { "C1", "IN_REVIEW" }, { "C2", "REVIEWED" } };
        for (String[] step : steps) {
            mockMvc.perform(post("/api/v1/predictions/claims-001/reviews").contentType(MediaType.APPLICATION_JSON)
                    .content("{\"claim_id\":\"" + step[0] + "\",\"decision_label\":\"COMPLIANT\",\"reviewer_id\":\"P\"}"))
                .andExpect(status().isCreated());
            mockMvc.perform(get("/api/v1/predictions/claims-001"))
                .andExpect(jsonPath("$.review_state").value(step[1]));
        }
    }

    @Test
    void rejectsInvalidPredictionContractsWithBadRequest() throws Exception {
        String wrongSchema = readContractExample("prediction-no-flags.json").replace("\"0.1.0\"", "\"0.2.0\"");
        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(wrongSchema))
            .andExpect(status().isBadRequest())
            .andExpect(jsonPath("$.code").value("CONTRACT_VALIDATION_ERROR"));

        String errorWithConfidence = """
            {
              "schema_version": "0.1.0",
              "event_id": "bad-001",
              "source_event_id": "evt-1",
              "post_id": "post-1",
              "replay_run_id": "run-1",
              "inference_status": "PARTIAL",
              "processed_at": "2026-12-18T10:00:00Z",
              "checks": [
                { "type": "prohibited_claim", "status": "NOT_FLAGGED", "evidence": [] },
                { "type": "exaggerated_claim", "status": "ERROR", "confidence": 0.5, "evidence": [] }
              ]
            }
            """;
        mockMvc.perform(post("/api/v1/predictions").contentType(MediaType.APPLICATION_JSON).content(errorWithConfidence))
            .andExpect(status().isBadRequest())
            .andExpect(jsonPath("$.code").value("CONTRACT_VALIDATION_ERROR"));
    }
}
