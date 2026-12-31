plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "dev.tinyvoice.testapp"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "dev.tinyvoice.testapp"
        minSdk = 28
        targetSdk = 35
        versionCode = 1
        versionName = "0.2.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DANDROID_PLATFORM=android-28")
                cFlags += listOf("-O3")
            }
        }
    }

    flavorDimensions += "engine"
    productFlavors {
        create("c11") {
            dimension = "engine"
            applicationId = "dev.tinyvoice.c11"
            resValue("string", "app_name", "TinyVoice C11")
            buildConfigField("String", "ENGINE_KIND", "\"c11\"")
        }
        create("blood") {
            dimension = "engine"
            applicationId = "dev.tinyvoice.blood"
            resValue("string", "app_name", "TinyVoice Blood")
            buildConfigField("String", "ENGINE_KIND", "\"blood\"")
        }
    }

    buildFeatures {
        buildConfig = true
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }

    sourceSets {
        getByName("main") {
            java.setSrcDirs(listOf("src/main/java", "${layout.buildDirectory.get().asFile}/generated/tinyvoice"))
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../../CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

val copyBridge = tasks.register<Copy>("copyTinyVoiceBridge") {
    from(file("../../TinyVoiceBridge.kt"))
    into(layout.buildDirectory.dir("generated/tinyvoice/dev/tinyvoice"))
}
tasks.named("preBuild") {
    dependsOn(copyBridge)
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.6.1")
}
