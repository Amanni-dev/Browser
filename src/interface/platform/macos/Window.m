// Copyright (C) 2026  Amanni
//
// hello@amanni.dev
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#include <string.h>
#include <stdlib.h>

typedef void (*InterfaceCallback)(const char* msg);

@interface InterfaceDelegate : NSObject <NSWindowDelegate, WKScriptMessageHandler>
@property (nonatomic, assign) InterfaceCallback callback;
@property (nonatomic, strong) WKWebView* webView;
@end

@implementation InterfaceDelegate
- (void)userContentController:(WKUserContentController*)userContentController
      didReceiveScriptMessage:(WKScriptMessage*)message {
    if (self.callback && [message.body isKindOfClass:[NSString class]]) {
        const char* str = [message.body UTF8String];
        self.callback(str);
    }
}
- (BOOL)windowShouldClose:(NSWindow*)sender {
    [NSApp terminate:nil];
    return YES;
}
@end

void* interface_window_create(void) {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

    NSRect frame = NSMakeRect(0, 0, 1024, 768);
    NSWindow* window = [[NSWindow alloc]
        initWithContentRect:frame
        styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable)
        backing:NSBackingStoreBuffered
        defer:NO];
    [window setTitle:@"Lightpanda"];
    [window center];

    WKWebViewConfiguration* config = [[WKWebViewConfiguration alloc] init];
    WKUserContentController* controller = [[WKUserContentController alloc] init];
    [config setUserContentController:controller];

    WKWebView* webView = [[WKWebView alloc] initWithFrame:frame configuration:config];
    [window setContentView:webView];

    InterfaceDelegate* delegate = [[InterfaceDelegate alloc] init];
    delegate.webView = webView;
    [controller addScriptMessageHandler:delegate name:@"zigBridge"];
    window.delegate = delegate;

    [window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    return (void*)delegate;
}

void interface_window_set_html(void* handle, const char* html) {
    InterfaceDelegate* delegate = (InterfaceDelegate*)handle;
    NSString* nsHtml = [NSString stringWithUTF8String:html];
    dispatch_async(dispatch_get_main_queue(), ^{
        [delegate.webView loadHTMLString:nsHtml baseURL:nil];
    });
}

void interface_window_set_html_async(void* handle, const char* html) {
    InterfaceDelegate* delegate = (InterfaceDelegate*)handle;
    NSString* nsHtml = [NSString stringWithUTF8String:html];
    dispatch_async(dispatch_get_main_queue(), ^{
        [delegate.webView loadHTMLString:nsHtml baseURL:nil];
    });
}

void interface_window_eval_js(void* handle, const char* js) {
    InterfaceDelegate* delegate = (InterfaceDelegate*)handle;
    NSString* nsJs = [NSString stringWithUTF8String:js];
    dispatch_async(dispatch_get_main_queue(), ^{
        [delegate.webView evaluateJavaScript:nsJs completionHandler:nil];
    });
}

void interface_window_bind(void* handle, InterfaceCallback cb) {
    InterfaceDelegate* delegate = (InterfaceDelegate*)handle;
    delegate.callback = cb;
}

void interface_window_run(void* handle) {
    (void)handle;
    [NSApp run];
}

void interface_window_flush(void* handle) {
    (void)handle;
    // Pump the main NSRunLoop so the UI stays responsive while the browser
    // pipeline runs synchronously on the main thread. Without this, eval_js /
    // set_html (dispatched async to the main queue) and redraw events pile up
    // and the app appears frozen for the entire duration of runner.wait + LLM
    // synthesis. distantPast = "don't block, drain only what's already queued".
    // The cap (64) prevents re-entrant starvation if a source re-queues itself.
    NSRunLoop* rl = [NSRunLoop mainRunLoop];
    NSDate* past = [NSDate distantPast];
    for (NSInteger i = 0; i < 64; i++) {
        if (![rl runMode:NSDefaultRunLoopMode beforeDate:past]) break;
    }
}

void interface_window_destroy(void* handle) {
    InterfaceDelegate* delegate = (InterfaceDelegate*)handle;
    [delegate.webView.window close];
    [delegate release];
}
