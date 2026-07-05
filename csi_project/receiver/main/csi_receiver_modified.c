/**
 * CSI接收节点 - 数据采集版（已修改，用于机器学习训练）
 *
 * 修改内容（相比原版只改了wifi_csi_cb函数）：
 *   - 新增 CSI_RAW 格式输出：每帧输出全部52个子载波幅度值
 *   - 输出为CSV格式，Python脚本可直接解析
 *   - 原有的统计输出保留不变
 *
 * 串口输出格式说明：
 *   CSI_RAW,帧号,时间戳ms,amp0,amp1,...,amp51,rssi
 *   CSI_STAT,帧号,avg_amp,variance,rssi,mac    ← 每10帧一次，监控用
 *
 * 开发板：立创小智 ESP32-S3
 * ESP-IDF：v5.1.x
 */

#include <stdio.h>
#include <string.h>
#include <math.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_timer.h"          /* ← 新增：用于获取时间戳 */
#include "nvs_flash.h"
#include "lwip/err.h"
#include "lwip/sys.h"
#include "lwip/inet.h"
#include "lwip/ip4_addr.h"

/* ===== 修改这两行为你的Wi-Fi账号密码 ===== */
#define WIFI_SSID      "cwx0203"
#define WIFI_PASS      "cwx668899CWX."
/* ========================================= */

#define WIFI_CONNECTED_BIT BIT0
#define WIFI_FAIL_BIT      BIT1
#define MAX_RETRY          5

static const char *TAG = "CSI_RX";
static EventGroupHandle_t s_wifi_event_group;
static int s_retry_num = 0;

/* ------ CSI数据统计 ------ */
#define CSI_SUBCARRIER_NUM  52   /* ESP32-S3 HT20模式有效子载波数 */
static float  g_amplitude_avg   = 0;
static float  g_amplitude_var   = 0;
static int    g_csi_frame_count = 0;

/* ============================================================
 * 【唯一修改的函数】CSI回调函数
 *
 * 改动说明：
 *   原版：每10帧打印一次avg_amp和variance（只有统计值）
 *   新版：每帧都打印CSI_RAW（52个子载波完整幅度），同时保留统计输出
 * ============================================================ */
static void wifi_csi_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf) {
        return;
    }

    /* --------------------------------------------------
     * 1. 解析原始CSI数据，计算52个子载波的幅度值
     *    格式：buf[2i]=虚部, buf[2i+1]=实部，int8_t类型
     * -------------------------------------------------- */
    int8_t *raw = info->buf;
    int len = info->len / 2;   /* 子载波总数 = 总字节数/2 */

    if (len <= 0) return;

    /* 取中间有效的52个子载波（去掉直流和边缘噪声） */
    int start     = (len > CSI_SUBCARRIER_NUM) ? (len - CSI_SUBCARRIER_NUM) / 2 : 0;
    int valid_num = (len > CSI_SUBCARRIER_NUM) ? CSI_SUBCARRIER_NUM : len;

    float amp[CSI_SUBCARRIER_NUM] = {0};
    float amp_sum    = 0;
    float amp_sq_sum = 0;

    for (int i = 0; i < valid_num; i++) {
        float imag = (float)raw[2 * (start + i)];
        float real = (float)raw[2 * (start + i) + 1];
        amp[i]     = sqrtf(imag * imag + real * real);
        amp_sum    += amp[i];
        amp_sq_sum += amp[i] * amp[i];
    }

    g_amplitude_avg = amp_sum / valid_num;
    g_amplitude_var = (amp_sq_sum / valid_num) - (g_amplitude_avg * g_amplitude_avg);
    g_csi_frame_count++;

    /* --------------------------------------------------
     * 2. 【新增】输出 CSI_RAW 格式（每帧都输出）
     *    Python脚本通过识别行首的 "CSI_RAW" 来解析
     *
     *    格式：CSI_RAW,帧号,时间戳(ms),amp0,amp1,...,amp51,rssi
     * -------------------------------------------------- */
    int64_t timestamp_ms = esp_timer_get_time() / 1000;  /* 微秒转毫秒 */

    printf("CSI_RAW,%d,%lld", g_csi_frame_count, timestamp_ms);
    for (int i = 0; i < valid_num; i++) {
        printf(",%.2f", (double)amp[i]);
    }
    /* 不足52个时补0（极少发生，但做兼容处理） */
    for (int i = valid_num; i < CSI_SUBCARRIER_NUM; i++) {
        printf(",0.00");
    }
    printf(",%d\n", (int)info->rx_ctrl.rssi);

    /* --------------------------------------------------
     * 3. 保留原有统计输出（每10帧一次，用于监控）
     *    格式：CSI_STAT,帧号,avg,var,rssi,mac
     * -------------------------------------------------- */
    if (g_csi_frame_count % 10 == 0) {
        uint8_t *m = info->mac;
        printf("CSI_STAT,%d,%.2f,%.2f,%d,%02x:%02x:%02x:%02x:%02x:%02x\n",
               g_csi_frame_count,
               (double)g_amplitude_avg,
               (double)g_amplitude_var,
               (int)info->rx_ctrl.rssi,
               m[0], m[1], m[2], m[3], m[4], m[5]);
    }
}

/* ============================================================
 * 以下代码与原版完全相同，一字未改
 * ============================================================ */

static void event_handler(void *arg, esp_event_base_t event_base,
                           int32_t event_id, void *event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_retry_num < MAX_RETRY) {
            esp_wifi_connect();
            s_retry_num++;
            ESP_LOGW(TAG, "Wi-Fi断开，重连中... (%d/%d)", s_retry_num, MAX_RETRY);
        } else {
            xEventGroupSetBits(s_wifi_event_group, WIFI_FAIL_BIT);
            ESP_LOGE(TAG, "Wi-Fi连接失败，请检查SSID和密码");
        }
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        ESP_LOGI(TAG, "获得IP地址: " IPSTR, IP2STR(&event->ip_info.ip));
        s_retry_num = 0;
        xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

static bool wifi_init_sta(void)
{
    s_wifi_event_group = xEventGroupCreate();

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    esp_event_handler_instance_t inst_any_id;
    esp_event_handler_instance_t inst_got_ip;
    ESP_ERROR_CHECK(esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID,
                                                        &event_handler, NULL, &inst_any_id));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP,
                                                        &event_handler, NULL, &inst_got_ip));

    wifi_config_t wifi_config = {
        .sta = {
            .ssid     = WIFI_SSID,
            .password = WIFI_PASS,
            .threshold.authmode = WIFI_AUTH_WPA_WPA2_PSK,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_start());

    EventBits_t bits = xEventGroupWaitBits(s_wifi_event_group,
                                           WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
                                           pdFALSE, pdFALSE,
                                           pdMS_TO_TICKS(15000));

    if (bits & WIFI_CONNECTED_BIT) {
        ESP_LOGI(TAG, "Wi-Fi连接成功: SSID=%s", WIFI_SSID);
        return true;
    } else {
        ESP_LOGE(TAG, "Wi-Fi连接失败");
        return false;
    }
}

static void csi_init(void)
{
    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = true,
        .ltf_merge_en      = true,
        .channel_filter_en = false,
        .manu_scale        = false,
        .shift             = 0,
    };
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(&wifi_csi_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));

    ESP_LOGI(TAG, "CSI已开启，等待数据...");
    ESP_LOGI(TAG, "串口输出格式:");
    ESP_LOGI(TAG, "  CSI_RAW,帧号,时间戳ms,amp0~amp51,rssi  ← 每帧，Python采集用");
    ESP_LOGI(TAG, "  CSI_STAT,帧号,avg,var,rssi,mac          ← 每10帧，监控用");
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    ESP_LOGI(TAG, "=== CSI接收节点启动（数据采集版）===");

    if (!wifi_init_sta()) {
        ESP_LOGE(TAG, "Wi-Fi初始化失败，系统停止");
        return;
    }

    csi_init();

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));
        ESP_LOGI(TAG, "--- 统计 --- 已收帧数: %d | 当前均值: %.2f | 当前方差: %.2f",
                 g_csi_frame_count, (double)g_amplitude_avg, (double)g_amplitude_var);

        if (g_csi_frame_count == 0) {
            ESP_LOGW(TAG, "还没收到CSI数据！请确认发射端在运行");
        }
    }
}
